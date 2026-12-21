"""Deliverable 6c (C3): Explanation instability as a misclassification detector.

Small-sample caveat: BUSI test has ~116 images (~10-25 errors for a strong classifier).
Bootstrap 95% CIs for AUROC will therefore be wide; never over-interpret small point gaps.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def topk_instability_score(
    r_bar_raw: np.ndarray,
    var_map: np.ndarray,
    top_k_frac: float = 0.20,
) -> float:
    """Mean OC-WAR patch variance V_i over the top-k patches ranked by pre-penalty r_bar_raw."""
    r = np.asarray(r_bar_raw, dtype=np.float64).ravel()
    v = np.asarray(var_map, dtype=np.float64).ravel()
    assert r.shape == v.shape
    k = max(1, int(round(top_k_frac * len(r))))
    idx = np.argsort(r)[-k:]
    return float(v[idx].mean())


def uncertainty_scores_from_probs(probs: np.ndarray, eps: float = 1e-12) -> Dict[str, np.ndarray]:
    """Return error-oriented uncertainty scores (higher = more likely misclassified)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    one_minus_msp = 1.0 - p.max(axis=1)
    entropy = -(p * np.log(p)).sum(axis=1)
    return {"one_minus_max_softmax": one_minus_msp, "predictive_entropy": entropy}


def fit_val_zscore_params(values: np.ndarray) -> Tuple[float, float]:
    """Fit (mean, std) strictly on validation split for leak-free score combination."""
    arr = np.asarray(values, dtype=np.float64)
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    return mu, (sd if sd > 1e-12 else 1.0)


def combine_instability_and_msp(
    instability: np.ndarray,
    one_minus_msp: np.ndarray,
    val_inst_params: Tuple[float, float],
    val_msp_params: Tuple[float, float],
    w_inst: float = 0.5,
) -> np.ndarray:
    """Simple leak-free z-score blend of instability and (1 - max_softmax)."""
    zi = (np.asarray(instability, dtype=np.float64) - val_inst_params[0]) / val_inst_params[1]
    zm = (np.asarray(one_minus_msp, dtype=np.float64) - val_msp_params[0]) / val_msp_params[1]
    return w_inst * zi + (1.0 - w_inst) * zm


def safe_auroc(is_error: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(is_error, dtype=int)
    s = np.asarray(score, dtype=np.float64)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def bootstrap_auroc_ci(
    is_error: np.ndarray,
    score: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Bootstrap 95% CI for AUROC, skipping single-class resamples."""
    y = np.asarray(is_error, dtype=int)
    s = np.asarray(score, dtype=np.float64)
    point = safe_auroc(y, s)
    if not np.isfinite(point):
        return {"estimate": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": int(len(y)), "n_errors": int(y.sum())}

    rng = np.random.default_rng(seed)
    boots = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        boots.append(float(roc_auc_score(yb, s[idx])))
    boots_arr = np.asarray(boots, dtype=np.float64)
    return {
        "estimate": point,
        "ci_lo": float(np.percentile(boots_arr, 100.0 * (alpha / 2.0))),
        "ci_hi": float(np.percentile(boots_arr, 100.0 * (1.0 - alpha / 2.0))),
        "n": int(n),
        "n_errors": int(y.sum()),
        "n_valid_boot": int(len(boots_arr)),
    }


def paired_bootstrap_auroc_diff(
    is_error: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap CI for (AUROC_b - AUROC_a)."""
    y = np.asarray(is_error, dtype=int)
    sa = np.asarray(score_a, dtype=np.float64)
    sb = np.asarray(score_b, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return {"diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    diff_pt = float(roc_auc_score(y, sb) - roc_auc_score(y, sa))
    rng = np.random.default_rng(seed)
    diffs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        diffs.append(float(roc_auc_score(yb, sb[idx]) - roc_auc_score(yb, sa[idx])))
    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "diff": diff_pt,
        "ci_lo": float(np.percentile(arr, 100.0 * (alpha / 2.0))),
        "ci_hi": float(np.percentile(arr, 100.0 * (1.0 - alpha / 2.0))),
    }


def evaluate_error_detection(
    y_true_test: np.ndarray,
    probs_test: np.ndarray,
    inst_test: np.ndarray,
    probs_val: np.ndarray,
    inst_val: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict:
    """Compare instability, 1-max_softmax, entropy, and leak-free combo on test errors."""
    is_err = (np.asarray(probs_test).argmax(axis=1) != np.asarray(y_true_test)).astype(int)
    u_val = uncertainty_scores_from_probs(probs_val)
    u_test = uncertainty_scores_from_probs(probs_test)

    p_inst = fit_val_zscore_params(inst_val)
    p_msp = fit_val_zscore_params(u_val["one_minus_max_softmax"])
    combo_test = combine_instability_and_msp(inst_test, u_test["one_minus_max_softmax"], p_inst, p_msp, w_inst=0.5)

    detectors = {
        "instability_topk_var": np.asarray(inst_test, dtype=np.float64),
        "one_minus_max_softmax": u_test["one_minus_max_softmax"],
        "predictive_entropy": u_test["predictive_entropy"],
        "combo_inst_plus_msp": combo_test,
    }

    aurocs = {name: bootstrap_auroc_ci(is_err, sc, n_boot=n_boot, seed=seed) for name, sc in detectors.items()}
    roc_curves = {}
    if len(np.unique(is_err)) == 2:
        for name, sc in detectors.items():
            fpr, tpr, _ = roc_curve(is_err, sc)
            roc_curves[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}

    return {
        "n_test": int(len(is_err)),
        "n_errors": int(is_err.sum()),
        "error_rate": float(is_err.mean()),
        "aurocs": aurocs,
        "paired_diffs_vs_msp": {
            "instability_minus_msp": paired_bootstrap_auroc_diff(is_err, detectors["one_minus_max_softmax"], detectors["instability_topk_var"], n_boot=n_boot, seed=seed),
            "combo_minus_msp": paired_bootstrap_auroc_diff(is_err, detectors["one_minus_max_softmax"], detectors["combo_inst_plus_msp"], n_boot=n_boot, seed=seed),
        },
        "roc_curves": roc_curves,
        "note": "Small-sample BUSI test set: interpret wide AUROC CIs cautiously.",
    }


def verify_c3_unit() -> None:
    """Deterministic unit checks for C3 instability scoring and leak-free AUROC."""
    # Pre-penalty ranking check: high-V patch stays in top-k of r_bar
    r = np.zeros((14, 14), dtype=np.float32)
    v = np.zeros((14, 14), dtype=np.float32)
    r[0, :10] = 1.0
    v[0, :10] = 0.25
    assert np.isclose(topk_instability_score(r, v, top_k_frac=10 / 196), 0.25)

    # Perfect separation -> AUROC = 1.0
    yt = np.array([0] * 10 + [1] * 10)
    pr_val = np.vstack([np.tile([0.9, 0.05, 0.05], (10, 1)), np.tile([0.6, 0.3, 0.1], (10, 1))])
    pr_tst = np.vstack([np.tile([0.9, 0.05, 0.05], (10, 1)), np.tile([0.55, 0.35, 0.1], (10, 1))])
    # Force last 10 test samples to be errors (pred=0, true=1)
    inst_val = np.array([0.05] * 10 + [0.30] * 10)
    inst_tst = np.array([0.05] * 10 + [0.35] * 10)
    res = evaluate_error_detection(yt, pr_tst, inst_tst, pr_val, inst_val, n_boot=200, seed=0)
    assert np.isclose(res["aurocs"]["instability_topk_var"]["estimate"], 1.0)
    assert np.isclose(res["aurocs"]["combo_inst_plus_msp"]["estimate"], 1.0)
    assert res["n_errors"] == 10

    # Single-class edge case -> NaN without crash
    assert np.isnan(safe_auroc(np.zeros(5, dtype=int), np.linspace(0, 1, 5)))
    print("[OK] C3 error-detector unit checks passed.")
