"""Attention extraction and standard Attention Rollout (Abnar & Zuidema, 2020)."""
from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.models import ordered_mae_noise


@torch.no_grad()
def extract_attentions(model: nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Run eval forward pass and return (logits, list_of_L_attn_tensors[(B, H, N, N)])."""
    was_training = model.training
    model.eval()

    if model.model_kind == "model_a":
        captured: List[torch.Tensor] = []
        handles = [
            blk.attn.attn_drop.register_forward_hook(lambda m, i, o, s=captured: s.append(i[0].detach()))
            for blk in model.backbone.blocks
        ]
        try:
            logits = model(x)
        finally:
            for h in handles:
                h.remove()
        attns = captured
    elif model.model_kind == "model_b":
        # CRITICAL: pass ordered noise so HF ViTMAEEmbeddings does not randomly permute patches when mask_ratio=0.0
        n_patches = model.backbone.embeddings.patch_embeddings.num_patches
        noise = ordered_mae_noise(x.shape[0], n_patches, device=x.device)
        out = model.backbone(pixel_values=x, noise=noise, output_attentions=True, return_dict=True)
        tokens = out.last_hidden_state
        assert tokens.shape[1] == 197, f"Expected 197 tokens, got {tokens.shape[1]} (check mask_ratio=0.0)"
        logits = model.head(model.head_norm(tokens[:, 0]))
        attns = [a.detach() for a in out.attentions]
    else:
        raise ValueError(f"Unsupported model_kind: {model.model_kind}")

    model.train(was_training)
    return logits, attns


def compute_rollout_from_attentions(
    attns: List[torch.Tensor],
    normalize: bool = True,
    return_matrix: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Compute CLS-to-patch Attention Rollout (B, 14, 14) from L attention tensors (B, H, 197, 197)."""
    assert len(attns) > 0, "Empty attention list."
    bsz, _, n_tok, n_tok2 = attns[0].shape
    assert n_tok == n_tok2 == 197, f"Expected (197, 197) attention, got ({n_tok}, {n_tok2})"

    device = attns[0].device
    eye = torch.eye(n_tok, device=device, dtype=torch.float32).unsqueeze(0)
    rollout = eye.expand(bsz, -1, -1).clone()

    for attn in attns:
        a = attn.float().mean(dim=1)
        a_hat = 0.5 * a + 0.5 * eye
        a_hat = a_hat / a_hat.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        rollout = torch.bmm(a_hat, rollout)

    cls_patch = rollout[:, 0, 1:]
    side = int(round((n_tok - 1) ** 0.5))
    maps = cls_patch.reshape(bsz, side, side)

    if normalize:
        flat = maps.flatten(1)
        mn = flat.min(dim=1, keepdim=True).values.view(bsz, 1, 1)
        mx = flat.max(dim=1, keepdim=True).values.view(bsz, 1, 1)
        maps = (maps - mn) / (mx - mn).clamp_min(1e-8)

    if return_matrix:
        return maps, rollout
    return maps


@torch.no_grad()
def attention_rollout(
    model: nn.Module,
    x: torch.Tensor,
    normalize: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convenience wrapper returning (logits, rollout_maps_14x14)."""
    logits, attns = extract_attentions(model, x)
    maps = compute_rollout_from_attentions(attns, normalize=normalize)
    return logits, maps


def upsample_map(map_14x14: np.ndarray, size: int = 224) -> np.ndarray:
    """Bicubic upsample a (14, 14) relevance map to (size, size) clipped to [0, 1]."""
    up = cv2.resize(map_14x14.astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
    mn, mx = float(up.min()), float(up.max())
    if mx - mn > 1e-8:
        up = (up - mn) / (mx - mn)
    return np.clip(up, 0.0, 1.0)


def verify_rollout(model: nn.Module, device: torch.device) -> None:
    """Unit-style check for attention row sums, rollout stochasticity, and map bounds."""
    x = torch.randn(2, 3, 224, 224, device=device)
    logits, attns = extract_attentions(model, x)
    assert len(attns) == model.num_layers
    for l_idx, a in enumerate(attns):
        assert a.shape == (2, 12, 197, 197), f"Layer {l_idx}: bad shape {a.shape}"
        err = (a.float().sum(dim=-1) - 1.0).abs().max().item()
        assert err < 1e-3, f"Layer {l_idx}: row sum max err {err:.2e}"

    maps, rmat = compute_rollout_from_attentions(attns, normalize=True, return_matrix=True)
    r_err = (rmat.sum(dim=-1) - 1.0).abs().max().item()
    assert r_err < 1e-3, f"Rollout matrix rows don't sum to 1 (max_err={r_err:.2e})"
    assert maps.shape == (2, 14, 14)
    assert torch.isfinite(maps).all() and maps.min() >= 0.0 and maps.max() <= 1.0 + 1e-6
    print(
        f"[OK] Rollout verified for {model.model_kind}: logits={tuple(logits.shape)}, "
        f"map={tuple(maps.shape)}, rollout_row_err={r_err:.2e}, "
        f"range=[{maps.min().item():.3f}, {maps.max().item():.3f}]"
    )
