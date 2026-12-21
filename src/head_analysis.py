"""Feature 4: 12x12 ViT head concentration sweep (entropy/Gini) and zero-ablation patching."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.rollout import attention_rollout, extract_attentions


def normalized_entropy(probs: np.ndarray, eps: float = 1e-12) -> float:
    """Normalized Shannon entropy in [0, 1] (0=single spike, 1=uniform)."""
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, None)
    s = p.sum()
    if s <= eps or len(p) <= 1:
        return 0.0
    p = p / s
    p_nz = p[p > 0.0]
    return float(-(p_nz * np.log(p_nz)).sum() / np.log(len(p)))


def gini_coefficient(values: np.ndarray, eps: float = 1e-12) -> float:
    """Gini concentration index in [0, 1] (0=uniform, ~1=single spike)."""
    x = np.sort(np.clip(np.asarray(values, dtype=np.float64).ravel(), 0.0, None))
    n = len(x)
    s = x.sum()
    if n == 0 or s <= eps:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x) / (n * s)) - (n + 1.0) / n)


def _get_attn_out_proj(model: nn.Module, layer_idx: int) -> nn.Module:
    """Return attention output projection module across timm and transformers 4.x/5.x."""
    if model.model_kind == "model_a":
        return model.backbone.blocks[layer_idx].attn.proj
    if model.model_kind == "model_b":
        if hasattr(model.backbone, "layers"):
            blk = model.backbone.layers[layer_idx]
            if hasattr(blk.attention, "o_proj"):
                return blk.attention.o_proj
            return blk.attention.output.dense
        if hasattr(model.backbone, "encoder") and hasattr(model.backbone.encoder, "layer"):
            return model.backbone.encoder.layer[layer_idx].attention.output.dense
    raise ValueError(f"Cannot locate attention out_proj for {model.model_kind} layer {layer_idx}")


@torch.no_grad()
def score_all_heads(
    model: nn.Module,
    x: torch.Tensor,
    metric: str = "entropy",
    top_k: int = 5,
) -> Dict:
    """Score all 12x12 CLS-to-patch attention heads and return top_k most concentrated heads."""
    _, attns = extract_attentions(model, x)
    n_layers = len(attns)
    n_heads = attns[0].shape[1]
    score_mat = np.zeros((n_layers, n_heads), dtype=np.float64)
    head_maps: Dict[Tuple[int, int], np.ndarray] = {}

    for l_idx, a in enumerate(attns):
        a_np = a[0].float().cpu().numpy()  # (H, 197, 197)
        for h_idx in range(n_heads):
            vec = a_np[h_idx, 0, 1:]  # CLS -> 196 patches
            score_mat[l_idx, h_idx] = normalized_entropy(vec) if metric == "entropy" else gini_coefficient(vec)
            mn, mx = float(vec.min()), float(vec.max())
            hm = ((vec - mn) / (mx - mn)) if mx - mn > 1e-8 else np.zeros_like(vec)
            head_maps[(l_idx, h_idx)] = hm.reshape(14, 14).astype(np.float32)

    flat = score_mat.ravel()
    # Most concentrated/suspicious: lowest entropy OR highest Gini
    order = np.argsort(flat) if metric == "entropy" else np.argsort(-flat)
    top_heads = []
    for idx in order[:top_k]:
        l_i, h_i = int(idx // n_heads), int(idx % n_heads)
        top_heads.append({"layer": l_i, "head": h_i, "score": float(score_mat[l_i, h_i]), "map_14": head_maps[(l_i, h_i)]})

    return {"metric": metric, "score_matrix": score_mat, "top_heads": top_heads}


@torch.no_grad()
def run_with_head_ablation(
    model: nn.Module,
    x: torch.Tensor,
    ablate_heads: Sequence[Tuple[int, int]],
    head_dim: int = 64,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Zero out specified (layer, head) slices in attention output projection and return (logits, rollout_14x14)."""
    by_layer: Dict[int, List[int]] = {}
    for l_i, h_i in ablate_heads:
        by_layer.setdefault(int(l_i), []).append(int(h_i))

    handles = []
    for l_i, heads in by_layer.items():
        proj = _get_attn_out_proj(model, l_i)

        def _pre_hook(module, inp, hs=heads):
            t = inp[0].clone()
            for h in hs:
                t[..., h * head_dim : (h + 1) * head_dim] = 0.0
            return (t,) + inp[1:]

        handles.append(proj.register_forward_pre_hook(_pre_hook))

    try:
        logits, rmap = attention_rollout(model, x, normalize=True)
    finally:
        for h in handles:
            h.remove()
    return logits, rmap[0].cpu().numpy()


def verify_head_analysis_unit() -> None:
    """Synthetic unit checks for entropy and Gini concentration bounds."""
    unif = np.full(196, 1.0 / 196.0)
    spike = np.zeros(196); spike[0] = 1.0
    assert np.isclose(normalized_entropy(unif), 1.0, atol=1e-6)
    assert np.isclose(normalized_entropy(spike), 0.0, atol=1e-6)
    assert np.isclose(gini_coefficient(unif), 0.0, atol=1e-6)
    assert gini_coefficient(spike) > 0.99
    print("[OK] Feature 4 head-analysis unit checks passed (entropy & Gini bounds).")
