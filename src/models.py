"""Model A (supervised timm ViT-B/16), Model B (HF MAE ViT-B/16), LLRD, and sanity checks."""
from __future__ import annotations

from typing import Dict, List, Tuple

import timm
import torch
import torch.nn as nn
from timm.layers import config as timm_cfg
from transformers import ViTImageProcessor, ViTMAEModel

from src.utils import IMAGENET_MEAN, IMAGENET_STD

MODEL_A_NAME = "vit_base_patch16_224"
MODEL_B_NAME = "facebook/vit-mae-base"


def ordered_mae_noise(batch_size: int, num_patches: int = 196, device: torch.device | None = None) -> torch.Tensor:
    """Deterministic increasing noise so ViTMAEEmbeddings.random_masking() preserves raster patch order 0..L-1."""
    return torch.arange(num_patches, device=device, dtype=torch.float32).unsqueeze(0).expand(batch_size, -1)


class TimmViTForClassification(nn.Module):
    """Model A: supervised ImageNet-pretrained ViT-B/16 (CLS-token head, fused_attn disabled)."""

    def __init__(
        self,
        model_name: str = MODEL_A_NAME,
        num_classes: int = 3,
        pretrained: bool = True,
        drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if hasattr(timm_cfg, "set_fused_attn"):
            timm_cfg.set_fused_attn(False)
        self.backbone = timm.create_model(
            model_name, pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate
        )
        # Belt-and-suspenders: explicitly disable fused_attn on every block for attention hooks
        for blk in getattr(self.backbone, "blocks", []):
            if hasattr(blk, "attn") and hasattr(blk.attn, "fused_attn"):
                blk.attn.fused_attn = False
        assert getattr(self.backbone, "global_pool", "token") == "token", (
            f"Expected CLS-token pooling, got {getattr(self.backbone, 'global_pool', None)}"
        )
        self.model_name = model_name
        self.model_kind = "model_a"
        self.num_layers = len(self.backbone.blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_norm_stats(self) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        cfg = timm.data.resolve_model_data_config(self.backbone)
        return tuple(float(v) for v in cfg["mean"]), tuple(float(v) for v in cfg["std"])


class MAEForClassification(nn.Module):
    """Model B: HF facebook/vit-mae-base encoder (mask_ratio=0.0) + CLS LayerNorm-Linear head."""

    def __init__(
        self,
        model_name: str = MODEL_B_NAME,
        num_classes: int = 3,
        pretrained: bool = True,
        drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if pretrained:
            self.backbone = ViTMAEModel.from_pretrained(model_name, attn_implementation="eager")
        else:
            from transformers import ViTMAEConfig
            cfg = ViTMAEConfig(mask_ratio=0.0)
            cfg._attn_implementation = "eager"
            self.backbone = ViTMAEModel(cfg)

        # CRITICAL: disable MAE's default 75% random masking for fine-tuning and explanation
        self.backbone.config.mask_ratio = 0.0
        if hasattr(self.backbone, "embeddings") and hasattr(self.backbone.embeddings, "config"):
            self.backbone.embeddings.config.mask_ratio = 0.0

        hidden = self.backbone.config.hidden_size
        self.head_norm = nn.LayerNorm(hidden)
        self.head_drop = nn.Dropout(drop_rate)
        self.head = nn.Linear(hidden, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

        self.model_name = model_name
        self.model_kind = "model_b"
        self.num_layers = self.backbone.config.num_hidden_layers
        self._verified_seq_len = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # CRITICAL: HF ViTMAEEmbeddings.random_masking() shuffles all 196 patches even when mask_ratio=0.0!
        n_patches = self.backbone.embeddings.patch_embeddings.num_patches
        noise = ordered_mae_noise(x.shape[0], n_patches, device=x.device)
        out = self.backbone(pixel_values=x, noise=noise, output_attentions=False, return_dict=True)
        tokens = out.last_hidden_state
        if not self._verified_seq_len:
            assert tokens.shape[1] == 197, (
                f"Expected 197 tokens (CLS + 196 patches), got {tokens.shape[1]}! "
                "Is mask_ratio=0.0 active?"
            )
            self._verified_seq_len = True
        cls_feat = self.head_drop(self.head_norm(tokens[:, 0]))
        return self.head(cls_feat)

    def get_norm_stats(self) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        try:
            proc = ViTImageProcessor.from_pretrained(self.model_name)
            return tuple(float(v) for v in proc.image_mean), tuple(float(v) for v in proc.image_std)
        except Exception as exc:
            print(f"[WARN] Could not load ViTImageProcessor stats ({exc}); using ImageNet defaults.")
            return IMAGENET_MEAN, IMAGENET_STD


def build_model(model_kind: str, num_classes: int = 3, pretrained: bool = True, drop_rate: float = 0.0) -> nn.Module:
    """Factory returning Model A ('model_a') or Model B ('model_b')."""
    if model_kind == "model_a":
        return TimmViTForClassification(MODEL_A_NAME, num_classes=num_classes, pretrained=pretrained, drop_rate=drop_rate)
    if model_kind == "model_b":
        return MAEForClassification(MODEL_B_NAME, num_classes=num_classes, pretrained=pretrained, drop_rate=drop_rate)
    raise ValueError(f"Unknown model_kind '{model_kind}'. Choose 'model_a' or 'model_b'.")


def _get_layer_id(name: str, model_kind: str, num_layers: int) -> int:
    """Map parameter name -> depth index in [0 .. num_layers + 1] for LLRD (transformers 4.x & 5.x safe)."""
    import re
    if model_kind == "model_a":
        if any(k in name for k in ("cls_token", "pos_embed", "patch_embed", "pos_drop", "patch_drop")):
            return 0
        m = re.search(r"blocks\.(\d+)\.", name)
        return int(m.group(1)) + 1 if m else num_layers + 1
    if "embeddings." in name:
        return 0
    m = re.search(r"(?:encoder\.layers?|layers)\.(\d+)\.", name)
    return int(m.group(1)) + 1 if m else num_layers + 1


def build_param_groups_with_llrd(
    model: nn.Module,
    base_lr: float,
    weight_decay: float = 0.05,
    layer_decay: float = 1.0,
) -> List[Dict]:
    """Create AdamW parameter groups with layer-wise LR decay and proper no-decay exclusions."""
    num_layers = model.num_layers
    max_layer = num_layers + 1
    grouped: Dict[Tuple[int, bool], Dict] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        no_decay = (
            param.ndim <= 1
            or name.endswith(".bias")
            or any(k in name for k in ("cls_token", "pos_embed", "position_embeddings", "norm", "layernorm"))
        )
        lid = _get_layer_id(name, model.model_kind, num_layers)
        scale = layer_decay ** (max_layer - lid)
        key = (lid, no_decay)
        if key not in grouped:
            grouped[key] = {
                "params": [],
                "lr": base_lr * scale,
                "weight_decay": 0.0 if no_decay else weight_decay,
                "layer_id": lid,
            }
        grouped[key]["params"].append(param)

    groups = list(grouped.values())
    unique_lids = sorted({g["layer_id"] for g in groups})
    if layer_decay < 1.0:
        assert len(unique_lids) >= num_layers + 2, (
            f"LLRD mismatch: expected >= {num_layers + 2} layer levels, got {unique_lids}"
        )
    lrs = sorted({round(g["lr"], 8) for g in groups})
    print(f"LLRD={layer_decay:.2f} | base_lr={base_lr:.2e} | param_groups={len(groups)} | min_lr={lrs[0]:.2e} | max_lr={lrs[-1]:.2e}")
    return groups


@torch.no_grad()
def verify_model_attention(model: nn.Module, device: torch.device) -> None:
    """Verify forward logits, 197 tokens, and eager attention maps (B, heads, 197, 197) summing to ~1."""
    was_training = model.training
    model.eval()
    x = torch.randn(2, 3, 224, 224, device=device)

    if model.model_kind == "model_a":
        captured: List[torch.Tensor] = []
        handles = []
        for blk in model.backbone.blocks:
            def _hook(module, inp, out, store=captured):
                # Recompute softmax(q@k^T * scale) directly? No—hook attn_drop input instead (exact probs!)
                pass
            handles.append(blk.attn.attn_drop.register_forward_hook(lambda m, i, o, s=captured: s.append(i[0].detach())))
        try:
            logits = model(x)
        finally:
            for h in handles:
                h.remove()
        attns = captured
    else:
        n_patches = model.backbone.embeddings.patch_embeddings.num_patches
        noise = ordered_mae_noise(x.shape[0], n_patches, device=x.device)
        out = model.backbone(pixel_values=x, noise=noise, output_attentions=True, return_dict=True)
        assert out.last_hidden_state.shape == (2, 197, 768), f"Unexpected hidden shape: {out.last_hidden_state.shape}"
        expected = torch.arange(n_patches, device=x.device)
        assert out.ids_restore is not None and torch.equal(out.ids_restore[0], expected), (
            "Model B patch tokens were shuffled! Check ordered_mae_noise."
        )
        logits = model.head(model.head_norm(out.last_hidden_state[:, 0]))
        attns = list(out.attentions)

    assert logits.shape == (2, 3), f"Unexpected logits shape: {logits.shape}"
    assert len(attns) == 12, f"Expected 12 attention tensors, got {len(attns)}"
    a0 = attns[0]
    assert a0.shape == (2, 12, 197, 197), f"Unexpected attention shape: {a0.shape}"
    row_sums = a0.float().sum(dim=-1)
    max_err = (row_sums - 1.0).abs().max().item()
    assert max_err < 1e-3, f"Attention rows do not sum to 1 (max_err={max_err:.4e})"
    print(f"[OK] {model.model_kind} ({model.model_name}): logits={tuple(logits.shape)}, "
          f"layers={len(attns)}, attn={tuple(a0.shape)}, row_sum_max_err={max_err:.2e}")
    model.train(was_training)
