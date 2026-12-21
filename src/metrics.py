"""Deliverable 6: Classification, stability, localization, faithfulness, and stats metrics."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


# ---------------------------------------------------------------------------
# 1. Classification
# ---------------------------------------------------------------------------
def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int = 3,
) -> Dict:
    """Accuracy, macro P/R/F1, confusion matrix, and OvR macro ROC-AUC."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = y_prob.argmax(axis=1)
    labels = list(range(num_classes))

    try:
        macro_auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro", labels=labels))
    except ValueError:
        macro_auc = float("nan")

    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_roc_auc_ovr": macro_auc,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


# ---------------------------------------------------------------------------
# 2. Stability (original vs. occluded)
# ---------------------------------------------------------------------------
def compute_stability_metrics(
    map_orig: np.ndarray,
    map_occ: np.ndarray,
    prob_orig: Optional[np.ndarray] = None,
    prob_occ: Optional[np.ndarray] = None,
    top_k_frac: float = 0.20,
) -> Dict:
    """Spearman rank corr, top-k overlap (Jaccard & recall), and optional pred consistency."""
    a = np.asarray(map_orig, dtype=np.float64).ravel()
    b = np.asarray(map_occ, dtype=np.float64).ravel()
    assert a.shape == b.shape, "map_orig and map_occ must have identical shape."

    if a.std() < 1e-12 or b.std() < 1e-12:
        rho = float("nan")
    else:
        rho = float(spearmanr(a, b).statistic)

    k = max(1, int(round(top_k_frac * len(a))))
    top_a = set(np.argsort(a)[-k:].tolist())
    top_b = set(np.argsort(b)[-k:].tolist())
    inter = len(top_a & top_b)
    union = len(top_a | top_b)
    out = {
        "spearman": rho,
        "topk_recall": float(inter / k),
        "topk_jaccard": float(inter / max(1, union)),
        "k_patches": int(k),
    }

    if prob_orig is not None and prob_occ is not None:
        po = np.asarray(prob_orig, dtype=np.float64)
        pc = np.asarray(prob_occ, dtype=np.float64)
        cls_o = int(po.argmax())
        cls_c = int(pc.argmax())
        out["same_pred"] = float(cls_o == cls_c)
        out["conf_delta"] = float(pc[cls_o] - po[cls_o])
        out["abs_conf_delta"] = float(abs(pc[cls_o] - po[cls_o]))
    return out


# ---------------------------------------------------------------------------
# 3. Localization (LESION IMAGES ONLY)
# ---------------------------------------------------------------------------
def iou_and_dice(pred_bin: np.ndarray, gt_mask: np.ndarray) -> Tuple[float, float]:
    """Binary IoU and Dice for a non-empty ground-truth lesion mask."""
    p = np.asarray(pred_bin, dtype=bool)
    g = np.asarray(gt_mask, dtype=bool)
    assert g.any(), "Localization metrics must exclude empty/normal masks!"
    inter = float(np.logical_and(p, g).sum())
    union = float(np.logical_or(p, g).sum())
    denom = float(p.sum() + g.sum())
    return inter / max(1.0, union), (2.0 * inter) / max(1.0, denom)


def compute_localization_metrics(
    heatmap_224: np.ndarray,
    gt_mask_224: np.ndarray,
    topk_fracs: Sequence[float] = (0.10, 0.20, 0.30),
    thresholds: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> Dict:
    """Fixed top-k area budget IoU/Dice, threshold-sweep IoU/Dice, and Pointing Game."""
    hm = np.asarray(heatmap_224, dtype=np.float64)
    gt = np.asarray(gt_mask_224, dtype=bool)
    assert hm.shape == gt.shape, f"Shape mismatch: {hm.shape} vs {gt.shape}"
    assert gt.any(), "Empty mask passed to compute_localization_metrics (exclude normal images!)."

    # Pointing Game: does max-relevance pixel fall inside lesion?
    peak_y, peak_x = np.unravel_index(int(np.argmax(hm)), hm.shape)
    pointing_hit = float(gt[peak_y, peak_x])

    # Fixed top-k area budgets (threshold-free comparison across methods)
    flat = hm.ravel()
    n_px = len(flat)
    topk_results: Dict[str, Dict[str, float]] = {}
    for frac in topk_fracs:
        k = max(1, int(round(frac * n_px)))
        pred = np.zeros(n_px, dtype=bool)
        pred[np.argsort(flat)[-k:]] = True
        iou, dice = iou_and_dice(pred.reshape(hm.shape), gt)
        topk_results[f"{int(round(frac * 100))}pct"] = {"iou": iou, "dice": dice}

    # Threshold sweep (assumes hm normalized to [0, 1])
    thresh_results: Dict[str, Dict[str, float]] = {}
    for th in thresholds:
        iou, dice = iou_and_dice(hm >= th, gt)
        thresh_results[f"{th:.1f}"] = {"iou": iou, "dice": dice}

    return {
        "pointing_game": pointing_hit,
        "topk": topk_results,
        "threshold_sweep": thresh_results,
    }


# ---------------------------------------------------------------------------
# 4. Faithfulness: Deletion & Insertion Curves (pluggable fill strategy)
# ---------------------------------------------------------------------------
def make_fill_baseline(
    x: torch.Tensor,
    strategy: str = "mean",
    blur_kernel: int = 31,
    blur_sigma: float = 10.0,
) -> torch.Tensor:
    """Return a full-image baseline tensor (3, H, W) for 'mean'/'zero' or 'blur' fill.

    In normalized tensor space, 0.0 equals the checkpoint dataset mean pixel.
    """
    if strategy in ("mean", "zero"):
        return torch.zeros_like(x)
    if strategy == "blur":
        return TF.gaussian_blur(x, kernel_size=[blur_kernel, blur_kernel], sigma=[blur_sigma, blur_sigma])
    raise ValueError(f"Unknown built-in fill strategy: '{strategy}'. Use 'mean', 'zero', or 'blur'.")


@torch.no_grad()
def deletion_insertion_curves(
    model: nn.Module,
    x: torch.Tensor,
    importance_14x14: np.ndarray,
    target_class: int,
    fill_strategy: str = "mean",
    n_steps: int = 14,
    patch_size: int = 16,
    custom_render_fn: Optional[Callable[[torch.Tensor, np.ndarray], torch.Tensor]] = None,
    chunk_size: int = 16,
    patch_order: Optional[np.ndarray] = None,
) -> Dict:
    """Compute Deletion & Insertion curves and AUCs for one normalized image (3, 224, 224).

    custom_render_fn(x, keep_mask_14x14_bool) -> rendered_image(3, 224, 224) lets C2 plug
    in MAE-decoder inpainting without duplicating this curve loop.
    """
    device = x.device
    model.eval()
    grid = importance_14x14.shape[0]
    n_patches = grid * grid  # 196

    if patch_order is None:
        order = np.argsort(-np.asarray(importance_14x14, dtype=np.float64).ravel(), kind="stable")
    else:
        order = np.asarray(patch_order, dtype=int)
    assert len(order) == n_patches

    counts = np.unique(np.round(np.linspace(0, n_patches, n_steps + 1)).astype(int))
    fracs = counts / float(n_patches)

    baseline = None if custom_render_fn is not None else make_fill_baseline(x, strategy=fill_strategy)

    def _render_batch(keep_masks: List[np.ndarray]) -> torch.Tensor:
        if custom_render_fn is not None:
            return torch.stack([custom_render_fn(x, km) for km in keep_masks], dim=0).to(device)
        m_t = torch.from_numpy(np.stack(keep_masks, axis=0)).to(device=device, dtype=torch.bool)
        m_px = m_t.repeat_interleave(patch_size, dim=1).repeat_interleave(patch_size, dim=2)
        m_px = m_px.unsqueeze(1).expand(-1, x.shape[0], -1, -1)
        x_b = x.unsqueeze(0).expand(len(keep_masks), -1, -1, -1)
        b_b = baseline.unsqueeze(0).expand(len(keep_masks), -1, -1, -1)
        return torch.where(m_px, x_b, b_b)

    del_masks: List[np.ndarray] = []
    ins_masks: List[np.ndarray] = []
    for c in counts:
        # Deletion: remove top-c patches (keep the rest)
        kd = np.ones(n_patches, dtype=bool)
        if c > 0:
            kd[order[:c]] = False
        del_masks.append(kd.reshape(grid, grid))

        # Insertion: keep ONLY top-c patches (fill the rest)
        ki = np.zeros(n_patches, dtype=bool)
        if c > 0:
            ki[order[:c]] = True
        ins_masks.append(ki.reshape(grid, grid))

    def _score_masks(masks: List[np.ndarray]) -> np.ndarray:
        probs_out = []
        for s in range(0, len(masks), chunk_size):
            batch = _render_batch(masks[s : s + chunk_size])
            lg = model(batch)
            pr = torch.softmax(lg, dim=-1)[:, target_class]
            probs_out.append(pr.cpu().numpy())
        return np.concatenate(probs_out, axis=0)

    del_curve = _score_masks(del_masks)
    ins_curve = _score_masks(ins_masks)

    return {
        "fracs": fracs,
        "deletion_curve": del_curve,
        "insertion_curve": ins_curve,
        "deletion_auc": _trapz(del_curve, fracs),   # lower = more faithful
        "insertion_auc": _trapz(ins_curve, fracs),  # higher = more faithful
    }


# ---------------------------------------------------------------------------
# 5. Statistics: Bootstrap 95% CIs & Paired Wilcoxon
# ---------------------------------------------------------------------------
def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
) -> Dict[str, float]:
    """Non-parametric bootstrap CI ignoring NaNs."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = np.array([stat_fn(arr[i]) for i in idx], dtype=np.float64)
    return {
        "estimate": float(stat_fn(arr)),
        "ci_lo": float(np.percentile(boots, 100.0 * (alpha / 2.0))),
        "ci_hi": float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0))),
        "n": int(len(arr)),
    }


def paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Two-sided paired Wilcoxon signed-rank test on finite paired values (diff = b - a)."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(xa) & np.isfinite(xb)
    xa, xb = xa[ok], xb[ok]
    diff = xb - xa
    if len(diff) == 0:
        return {"n": 0, "mean_diff": float("nan"), "median_diff": float("nan"), "stat": float("nan"), "p_value": float("nan")}
    if np.allclose(diff, 0.0):
        return {"n": int(len(diff)), "mean_diff": 0.0, "median_diff": 0.0, "stat": 0.0, "p_value": 1.0}
    res = wilcoxon(xb, xa, zero_method="wilcox", alternative="two-sided")
    return {
        "n": int(len(diff)),
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
        "stat": float(res.statistic),
        "p_value": float(res.pvalue),
    }


def verify_metrics_unit() -> None:
    """Fast deterministic unit checks for every metric group."""
    # Classification
    yt = np.array([0, 0, 1, 1, 2, 2])
    yp = np.array([[0.9, 0.05, 0.05], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1],
                   [0.05, 0.9, 0.05], [0.1, 0.1, 0.8], [0.05, 0.05, 0.9]])
    cm = compute_classification_metrics(yt, yp)
    assert cm["accuracy"] == 1.0 and cm["macro_f1"] == 1.0 and np.isclose(cm["macro_roc_auc_ovr"], 1.0)

    # Stability: identical maps -> rho=1, topk=1; inverted maps -> rho=-1
    g = np.linspace(0, 1, 196).reshape(14, 14)
    st_same = compute_stability_metrics(g, g, yp[0], yp[0])
    assert np.isclose(st_same["spearman"], 1.0) and np.isclose(st_same["topk_jaccard"], 1.0) and st_same["same_pred"] == 1.0
    st_inv = compute_stability_metrics(g, 1.0 - g)
    assert np.isclose(st_inv["spearman"], -1.0)
    st_const = compute_stability_metrics(g, np.zeros_like(g))
    assert np.isnan(st_const["spearman"])

    # Localization: perfect match -> IoU=1, Dice=1, Pointing=1
    gt = np.zeros((224, 224), dtype=np.uint8)
    gt[50:100, 50:100] = 1
    loc = compute_localization_metrics(gt.astype(np.float32), gt)
    assert loc["pointing_game"] == 1.0 and loc["threshold_sweep"]["0.5"]["iou"] == 1.0

    # Empty mask MUST raise
    try:
        compute_localization_metrics(gt.astype(np.float32), np.zeros_like(gt))
        raise AssertionError("Empty mask should have raised!")
    except AssertionError as e:
        assert "Empty mask" in str(e)

    # Bootstrap & Wilcoxon
    x = np.linspace(0.0, 1.0, 50)
    ci = bootstrap_ci(x, n_boot=500, seed=0)
    assert ci["ci_lo"] < ci["estimate"] < ci["ci_hi"]
    wt_same = paired_wilcoxon(x, x)
    assert wt_same["p_value"] == 1.0
    wt_shift = paired_wilcoxon(x, x + 0.5)
    assert wt_shift["p_value"] < 1e-6

    print("[OK] All Deliverable 6 metric & statistics unit checks passed.")
