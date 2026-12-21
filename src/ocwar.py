"""Mask-aware Occlusion-Consistency Weighted Attention Rollout (OC-WAR)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.rollout import attention_rollout


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    """Normalize a 2D array to [0, 1] safely."""
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn > 1e-8:
        return ((arr - mn) / (mx - mn)).astype(np.float32)
    return np.zeros_like(arr, dtype=np.float32)


def sample_patch_masks(
    k: int,
    grid_size: int = 14,
    mask_ratio_range: Tuple[float, float] = (0.10, 0.30),
    rng: Optional[np.random.Generator] = None,
    base_seed: Optional[int] = None,
) -> np.ndarray:
    """Sample K boolean visibility masks of shape (K, 14, 14) with reproducible per-mask seeds."""
    n_patches = grid_size * grid_size
    lo, hi = mask_ratio_range
    vis = np.ones((k, n_patches), dtype=bool)
    for j in range(k):
        mask_rng = (
            np.random.default_rng(int(base_seed) + j)
            if base_seed is not None
            else (rng if rng is not None else np.random.default_rng(42 + j))
        )
        ratio = lo if lo == hi else float(mask_rng.uniform(lo, hi))
        n_hide = max(1, min(n_patches - 1, int(round(ratio * n_patches))))
        hide_idx = mask_rng.choice(n_patches, size=n_hide, replace=False)
        vis[j, hide_idx] = False
    return vis.reshape(k, grid_size, grid_size)


def apply_patch_mask_to_tensor(
    x: torch.Tensor,
    vis_masks: np.ndarray,
    patch_size: int = 16,
    fill_value: float = 0.0,
) -> torch.Tensor:
    """Create K masked image variants (K, 3, H, W) from one normalized image (3, H, W).

    fill_value=0.0 corresponds to the checkpoint mean pixel in normalized space.
    """
    k, gh, gw = vis_masks.shape
    variants = x.unsqueeze(0).expand(k, -1, -1, -1).clone()
    # Upsample (K, gh, gw) bool mask to (K, 1, H, W) pixel mask
    m_t = torch.from_numpy(vis_masks).to(device=x.device, dtype=torch.bool)
    m_px = m_t.repeat_interleave(patch_size, dim=1).repeat_interleave(patch_size, dim=2)
    m_px = m_px.unsqueeze(1).expand(-1, x.shape[0], -1, -1)
    variants[~m_px] = fill_value
    return variants


def aggregate_mask_aware(
    variant_maps: np.ndarray,
    vis_masks: np.ndarray,
    fallback_map: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-patch mean R_bar and variance V ONLY over variants where patch i is visible.

    Returns (r_bar[14,14], var_map[14,14], vis_count[14,14]).
    """
    assert variant_maps.shape == vis_masks.shape, "variant_maps and vis_masks shapes must match."
    vm = variant_maps.astype(np.float64)
    w = vis_masks.astype(np.float64)
    vis_count = w.sum(axis=0)  # (14, 14)

    safe_cnt = np.maximum(vis_count, 1.0)
    r_bar = (vm * w).sum(axis=0) / safe_cnt
    # Population variance over visible variants (defined cleanly when vis_count >= 1; 0 when vis_count <= 1)
    sq_diff = ((vm - r_bar[None, :, :]) ** 2) * w
    var_map = sq_diff.sum(axis=0) / safe_cnt

    unseen = vis_count == 0
    if np.any(unseen):
        if fallback_map is not None:
            r_bar[unseen] = fallback_map[unseen]
        else:
            r_bar[unseen] = 0.0
        var_map[unseen] = 0.0

    return r_bar.astype(np.float32), var_map.astype(np.float32), vis_count.astype(np.int32)


def apply_variance_penalty(
    r_bar: np.ndarray,
    var_map: np.ndarray,
    lam: float = 0.5,
    normalize: bool = True,
) -> np.ndarray:
    """Compute OC-WAR score S_i = R_bar_i * exp(-lam * V_i), optionally normalized to [0, 1]."""
    score = r_bar.astype(np.float32) * np.exp(-float(lam) * var_map.astype(np.float32))
    return _minmax_norm(score) if normalize else score


@torch.no_grad()
def ocwar_explain(
    model: nn.Module,
    x: torch.Tensor,
    k: int = 5,
    mask_ratio_range: Tuple[float, float] = (0.10, 0.30),
    lam: float = 0.5,
    fill_value: float = 0.0,
    seed: int = 42,
    normalize_variants: bool = True,
    chunk_size: int = 8,
) -> Dict:
    """Run mask-aware OC-WAR on a single normalized image tensor (3, 224, 224).

    Note: standard Attention Rollout is class-agnostic; target_class is locked from the
    original prediction to track prediction consistency across the K occluded variants.
    """
    device = x.device
    model.eval()

    # 1) Original image prediction & rollout
    orig_logits, orig_map_t = attention_rollout(model, x.unsqueeze(0), normalize=normalize_variants)
    orig_probs = torch.softmax(orig_logits, dim=-1)[0]
    target_class = int(orig_probs.argmax().item())
    orig_conf = float(orig_probs[target_class].item())
    orig_map = orig_map_t[0].cpu().numpy().astype(np.float32)

    # 2) K mildly occluded variants (10-30% patch masking)
    vis_masks = sample_patch_masks(k=k, grid_size=14, mask_ratio_range=mask_ratio_range, base_seed=seed)
    variants = apply_patch_mask_to_tensor(x, vis_masks, patch_size=16, fill_value=fill_value)

    var_maps_list: List[np.ndarray] = []
    var_probs_list: List[np.ndarray] = []
    for start in range(0, k, chunk_size):
        chunk = variants[start : start + chunk_size].to(device)
        lg, mp = attention_rollout(model, chunk, normalize=normalize_variants)
        var_maps_list.append(mp.cpu().numpy())
        var_probs_list.append(torch.softmax(lg, dim=-1).cpu().numpy())

    variant_maps = np.concatenate(var_maps_list, axis=0)   # (K, 14, 14)
    variant_probs = np.concatenate(var_probs_list, axis=0) # (K, C)

    # 3) Mask-aware mean and variance (strictly over visible variants)
    r_bar, var_map, vis_count = aggregate_mask_aware(variant_maps, vis_masks, fallback_map=orig_map)

    # 4) Final score + ablations
    score_map = apply_variance_penalty(r_bar, var_map, lam=lam, normalize=True)
    mean_only_map = _minmax_norm(r_bar)

    return {
        "score_map": score_map,
        "mean_only_map": mean_only_map,
        "r_bar_raw": r_bar,
        "var_map": var_map,
        "orig_map": orig_map,
        "vis_count": vis_count,
        "n_unseen_patches": int((vis_count == 0).sum()),
        "target_class": target_class,
        "orig_conf": orig_conf,
        "variant_target_probs": variant_probs[:, target_class],
        "variant_pred_match_rate": float((variant_probs.argmax(axis=1) == target_class).mean()),
    }


def verify_ocwar_unit() -> None:
    """Deterministic unit checks for mask-awareness, zero-variance identity, and lambda penalty."""
    k, s = 5, 14
    vis = sample_patch_masks(k=k, grid_size=s, mask_ratio_range=(0.2, 0.2), rng=np.random.default_rng(0))

    # 1) Constant map across variants -> V == 0 and OC-WAR(lam) == plain mean
    base = np.linspace(0.0, 1.0, s * s, dtype=np.float32).reshape(s, s)
    const_vars = np.repeat(base[None, :, :], k, axis=0)
    r_bar, var_map, _ = aggregate_mask_aware(const_vars, vis, fallback_map=base)
    assert np.allclose(var_map, 0.0, atol=1e-7), "Constant variants must yield zero variance!"
    s0 = apply_variance_penalty(r_bar, var_map, lam=0.0, normalize=False)
    s1 = apply_variance_penalty(r_bar, var_map, lam=1.0, normalize=False)
    assert np.allclose(s0, s1, atol=1e-7), "Zero variance must be invariant to lambda!"

    # 2) Mask-awareness: corrupting ONLY hidden patches must NOT affect r_bar or var_map
    corrupted = const_vars.copy()
    corrupted[~vis] = 9999.0
    r_bar2, var_map2, _ = aggregate_mask_aware(corrupted, vis, fallback_map=base)
    assert np.allclose(r_bar, r_bar2, atol=1e-6), "Hidden patch leaked into r_bar!"
    assert np.allclose(var_map, var_map2, atol=1e-6), "Hidden patch leaked into var_map!"

    # 3) Higher variance must strictly lower unnormalized OC-WAR weight when lam > 0
    rb = np.array([[0.5, 0.5]], dtype=np.float32)
    vm = np.array([[0.0, 0.2]], dtype=np.float32)
    sc = apply_variance_penalty(rb, vm, lam=1.0, normalize=False)
    assert sc[0, 1] < sc[0, 0], "Higher variance must receive smaller score!"
    print("[OK] OC-WAR unit checks passed (zero-var identity, mask-awareness, penalty monotonicity).")
