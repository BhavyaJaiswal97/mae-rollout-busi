"""Extra ViT attribution methods: Gradient Attention Rollout (Chefer et al.) and ViT Grad-CAM."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.models import ordered_mae_noise
from src.rollout import attention_rollout, upsample_map


def _normalize_01(arr: np.ndarray) -> np.ndarray:
    """Scale a 2D relevance map linearly to [0, 1] without NaNs on constant maps."""
    arr = np.asarray(arr, dtype=np.float32)
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn > 1e-8:
        return np.clip((arr - mn) / (mx - mn), 0.0, 1.0)
    return np.zeros_like(arr, dtype=np.float32)


def _get_last_norm_module(model: nn.Module) -> nn.Module:
    """Return the final transformer block's LayerNorm across timm and transformers 4.x/5.x."""
    if model.model_kind == "model_a":
        return model.backbone.blocks[-1].norm1
    if model.model_kind == "model_b":
        if hasattr(model.backbone, "layers"):
            return model.backbone.layers[-1].layernorm_before
        if hasattr(model.backbone, "encoder") and hasattr(model.backbone.encoder, "layer"):
            return model.backbone.encoder.layer[-1].layernorm_before
    raise ValueError(f"Could not locate last block LayerNorm for model_kind={model.model_kind}")


def _forward_with_retained_attentions(
    model: nn.Module, x: torch.Tensor
) -> Tuple[torch.Tensor, List[torch.Tensor], List]:
    """Run eval forward pass keeping gradient graph on every layer's attention tensor."""
    handles = []
    attns: List[torch.Tensor] = []

    if model.model_kind == "model_a":
        def _cap(m, inp, out):
            t = inp[0]
            t.retain_grad()
            attns.append(t)

        handles = [blk.attn.attn_drop.register_forward_hook(_cap) for blk in model.backbone.blocks]
        logits = model(x)
    elif model.model_kind == "model_b":
        n_patches = model.backbone.embeddings.patch_embeddings.num_patches
        noise = ordered_mae_noise(x.shape[0], n_patches, device=x.device)
        out = model.backbone(pixel_values=x, noise=noise, output_attentions=True, return_dict=True)
        tokens = out.last_hidden_state
        assert tokens.shape[1] == 197, f"Expected 197 tokens, got {tokens.shape[1]} (check mask_ratio=0.0)"
        for a in out.attentions:
            a.retain_grad()
            attns.append(a)
        logits = model.head(model.head_norm(tokens[:, 0]))
    else:
        raise ValueError(f"Unsupported model_kind: {model.model_kind}")

    return logits, attns, handles


def gradient_attention_rollout(
    model: nn.Module,
    x: torch.Tensor,
    target_class: Optional[int] = None,
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Compute Chefer-style gradient-weighted attention rollout map (14x14 and 224x224 in [0,1])."""
    assert x.ndim == 4 and x.shape[0] == 1, "Pass a single batched image tensor of shape (1, 3, 224, 224)."
    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    handles = []
    try:
        with torch.enable_grad():
            logits, attns, handles = _forward_with_retained_attentions(model, x)
            cls_idx = int(logits.argmax(dim=-1).item()) if target_class is None else int(target_class)
            logits[0, cls_idx].backward()

            n_tok = attns[0].shape[-1]
            r = torch.eye(n_tok, device=x.device, dtype=torch.float32)
            for a in attns:
                grad = a.grad
                assert grad is not None, "Missing attention gradient (check eager attention / fused_attn=False)."
                cam = (grad.float() * a.float()).clamp(min=0.0).mean(dim=1)[0]  # (197, 197)
                r = r + torch.matmul(cam, r)

            map_14 = r[0, 1:].reshape(14, 14).detach().cpu().numpy()
            map_14 = _normalize_01(map_14)
            map_224 = upsample_map(map_14, size=224)
            return logits.detach(), map_14, map_224
    finally:
        for h in handles:
            h.remove()
        model.zero_grad(set_to_none=True)
        model.train(was_training)


def vit_gradcam(
    model: nn.Module,
    x: torch.Tensor,
    target_class: Optional[int] = None,
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Compute ViT Grad-CAM over the 196 patch tokens of the final block's LayerNorm."""
    assert x.ndim == 4 and x.shape[0] == 1, "Pass a single batched image tensor of shape (1, 3, 224, 224)."
    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    holder = {}
    target_layer = _get_last_norm_module(model)

    def _fwd_hook(module, inp, out):
        out.retain_grad()
        holder["acts"] = out

    handle = target_layer.register_forward_hook(_fwd_hook)
    try:
        with torch.enable_grad():
            logits = model(x)
            cls_idx = int(logits.argmax(dim=-1).item()) if target_class is None else int(target_class)
            logits[0, cls_idx].backward()

            acts = holder["acts"]       # (1, 197, D)
            grads = acts.grad           # (1, 197, D)
            assert grads is not None, "Missing LayerNorm activation gradient."
            patch_acts = acts[0, 1:, :].float()    # (196, D)
            patch_grads = grads[0, 1:, :].float()  # (196, D)
            weights = patch_grads.mean(dim=0)      # (D,)
            cam = torch.relu((patch_acts * weights.unsqueeze(0)).sum(dim=-1))  # (196,)
            map_14 = _normalize_01(cam.reshape(14, 14).detach().cpu().numpy())
            map_224 = upsample_map(map_14, size=224)
            return logits.detach(), map_14, map_224
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
        model.train(was_training)


def compute_attribution(
    model: nn.Module,
    x: torch.Tensor,
    method: str = "rollout",
    target_class: Optional[int] = None,
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Unified dispatcher returning (logits, map_14x14, map_224x224) in [0, 1]."""
    if method == "rollout":
        with torch.no_grad():
            lg, mp = attention_rollout(model, x, normalize=True)
        m14 = _normalize_01(mp[0].cpu().numpy())
        return lg, m14, upsample_map(m14, size=224)
    if method == "grad_rollout":
        return gradient_attention_rollout(model, x, target_class=target_class)
    if method == "gradcam":
        return vit_gradcam(model, x, target_class=target_class)
    raise ValueError(f"Unknown attribution method '{method}'. Use 'rollout', 'grad_rollout', or 'gradcam'.")


def verify_attributions_unit(model: nn.Module, device: torch.device) -> None:
    """Verify shape (14x14 and 224x224), finite values, and [0, 1] bounds for all methods."""
    x = torch.randn(1, 3, 224, 224, device=device)
    for m in ("rollout", "grad_rollout", "gradcam"):
        lg, m14, m224 = compute_attribution(model, x, method=m)
        assert m14.shape == (14, 14) and m224.shape == (224, 224)
        assert np.isfinite(m14).all() and np.isfinite(m224).all()
        assert m14.min() >= 0.0 and m14.max() <= 1.0 + 1e-6
        assert m224.min() >= 0.0 and m224.max() <= 1.0 + 1e-6
        print(f"[OK] {model.model_kind} | {m:12s} | logits={tuple(lg.shape)} | m14 range=[{m14.min():.3f}, {m14.max():.3f}]")
