"""Feature 8: Per-patch MAE reconstruction-error map and correlation with OC-WAR variance V_i."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from src.mae_inpainter import MAEInpainter


def _corr_pair(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    fa = np.asarray(a, dtype=np.float64).ravel()
    fb = np.asarray(b, dtype=np.float64).ravel()
    if len(fa) < 3 or fa.std() < 1e-12 or fb.std() < 1e-12:
        return float("nan"), float("nan")
    return float(spearmanr(fa, fb).statistic), float(pearsonr(fa, fb).statistic)


def per_patch_mse_14x14(raw_orig_01: np.ndarray, raw_recon_01: np.ndarray, patch_size: int = 16) -> np.ndarray:
    """Compute per-patch MSE over 14x14 grid from two (224, 224) grayscale [0,1] images."""
    a = np.asarray(raw_orig_01, dtype=np.float32)
    b = np.asarray(raw_recon_01, dtype=np.float32)
    assert a.shape == b.shape, f"Shape mismatch: {a.shape} vs {b.shape}"
    sq = (a - b) ** 2
    gh, gw = a.shape[0] // patch_size, a.shape[1] // patch_size
    return sq[: gh * patch_size, : gw * patch_size].reshape(gh, patch_size, gw, patch_size).mean(axis=(1, 3))


def compute_mae_recon_error_map(
    inpainter: MAEInpainter,
    x_src: torch.Tensor,
    keep_mask_14x14: np.ndarray,
    src_mean: Tuple[float, ...],
    src_std: Tuple[float, ...],
    var_map_14x14: np.ndarray,
) -> Dict:
    """Reconstruct masked patches with MAE decoder, compute 14x14 error map, and correlate with V_i."""
    raw_orig = inpainter._to_raw01(x_src, src_mean, src_std)[0].detach().cpu().numpy()
    x_rec = inpainter.inpaint_single(x_src, keep_mask_14x14, src_mean=src_mean, src_std=src_std)
    raw_rec = inpainter._to_raw01(x_rec, src_mean, src_std)[0].detach().cpu().numpy()

    err_14 = per_patch_mse_14x14(raw_orig, raw_rec, patch_size=inpainter.patch_size)
    mn, mx = float(err_14.min()), float(err_14.max())
    err_norm = ((err_14 - mn) / (mx - mn)).astype(np.float32) if mx - mn > 1e-8 else np.zeros_like(err_14)

    rho_all, pear_all = _corr_pair(err_14, var_map_14x14)
    masked_bool = ~np.asarray(keep_mask_14x14, dtype=bool)
    rho_mask, pear_mask = _corr_pair(err_14[masked_bool], var_map_14x14[masked_bool])

    return {
        "raw_recon": raw_rec,
        "err_raw_14": err_14,
        "err_norm_14": err_norm,
        "mean_masked_mse": float(err_14[masked_bool].mean()) if masked_bool.any() else 0.0,
        "spearman_all": rho_all,
        "pearson_all": pear_all,
        "spearman_masked": rho_mask,
        "pearson_masked": pear_mask,
    }


def verify_recon_error_unit() -> None:
    """Synthetic unit checks for exact per-patch MSE and correlation with variance map."""
    orig = np.zeros((224, 224), dtype=np.float32)
    rec = np.zeros((224, 224), dtype=np.float32)
    # Perturb top-left 16x16 patch by +0.5 -> MSE = 0.25 exactly
    rec[:16, :16] = 0.5
    mse = per_patch_mse_14x14(orig, rec, patch_size=16)
    assert mse.shape == (14, 14)
    assert np.isclose(mse[0, 0], 0.25) and np.isclose(mse[1, 1], 0.0)
    rho, pear = _corr_pair(mse, mse)
    assert np.isclose(rho, 1.0) and np.isclose(pear, 1.0)
    print("[OK] Feature 8 MAE reconstruction-error unit checks passed.")
