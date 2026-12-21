"""Feature 3: Pairwise attribution agreement matrices (Spearman, Top-20% IoU, SSIM)."""
from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy.stats import spearmanr

from src.metrics import iou_and_dice


def compute_ssim(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    """Structural Similarity Index (Wang et al. 2004) between two 2D [0,1] maps."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    assert x.shape == y.shape, f"SSIM shape mismatch: {x.shape} vs {y.shape}"
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    ksize = (11, 11)
    sigma = 1.5
    mu_x = cv2.GaussianBlur(x, ksize, sigma)
    mu_y = cv2.GaussianBlur(y, ksize, sigma)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y

    sig_x2 = cv2.GaussianBlur(x * x, ksize, sigma) - mu_x2
    sig_y2 = cv2.GaussianBlur(y * y, ksize, sigma) - mu_y2
    sig_xy = cv2.GaussianBlur(x * y, ksize, sigma) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def compute_topk_iou(a: np.ndarray, b: np.ndarray, top_k_frac: float = 0.20) -> float:
    """IoU between the top-k% highest-scoring regions of two 2D maps."""
    fa = np.asarray(a, dtype=np.float64).ravel()
    fb = np.asarray(b, dtype=np.float64).ravel()
    assert fa.shape == fb.shape
    k = max(1, int(round(top_k_frac * len(fa))))
    ba = np.zeros(len(fa), dtype=bool)
    bb = np.zeros(len(fb), dtype=bool)
    ba[np.argsort(fa)[-k:]] = True
    bb[np.argsort(fb)[-k:]] = True
    iou, _ = iou_and_dice(ba, bb)
    return float(iou)


def compute_pairwise_spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation between flattened maps (NaN if either map is constant)."""
    fa = np.asarray(a, dtype=np.float64).ravel()
    fb = np.asarray(b, dtype=np.float64).ravel()
    if fa.std() < 1e-12 or fb.std() < 1e-12:
        return float("nan")
    return float(spearmanr(fa, fb).statistic)


def compute_agreement_matrices(
    maps_by_name: Dict[str, np.ndarray],
    top_k_frac: float = 0.20,
) -> Tuple[List[str], Dict[str, np.ndarray]]:
    """Build symmetric N x N agreement matrices for Spearman, Top-k IoU, and SSIM."""
    names = list(maps_by_name.keys())
    n = len(names)
    mats = {
        "spearman": np.full((n, n), np.nan, dtype=np.float64),
        "topk_iou": np.full((n, n), np.nan, dtype=np.float64),
        "ssim": np.full((n, n), np.nan, dtype=np.float64),
    }
    for i in range(n):
        for j in range(i, n):
            mi, mj = maps_by_name[names[i]], maps_by_name[names[j]]
            sp = compute_pairwise_spearman(mi, mj)
            io = compute_topk_iou(mi, mj, top_k_frac=top_k_frac)
            ss = compute_ssim(mi, mj, data_range=1.0)
            mats["spearman"][i, j] = mats["spearman"][j, i] = sp
            mats["topk_iou"][i, j] = mats["topk_iou"][j, i] = io
            mats["ssim"][i, j] = mats["ssim"][j, i] = ss
    return names, mats


def verify_agreement_unit() -> None:
    """Synthetic unit checks for Spearman, Top-20% IoU, and SSIM identities."""
    g = np.linspace(0.0, 1.0, 224 * 224, dtype=np.float32).reshape(224, 224)
    assert np.isclose(compute_pairwise_spearman(g, g), 1.0)
    assert np.isclose(compute_topk_iou(g, g, 0.20), 1.0)
    assert np.isclose(compute_ssim(g, g), 1.0, atol=1e-5)

    assert np.isclose(compute_pairwise_spearman(g, 1.0 - g), -1.0)
    assert np.isclose(compute_topk_iou(g, 1.0 - g, 0.20), 0.0)
    assert np.isnan(compute_pairwise_spearman(g, np.zeros_like(g)))

    names, mats = compute_agreement_matrices({"m1": g, "m2": 1.0 - g})
    assert names == ["m1", "m2"] and mats["ssim"].shape == (2, 2)
    assert np.isclose(mats["topk_iou"][0, 1], 0.0)
    print("[OK] Feature 3 agreement unit checks passed (Spearman, Top-20% IoU, SSIM).")
