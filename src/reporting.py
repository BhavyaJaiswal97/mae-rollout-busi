"""Feature 9: ECE calibration, class-switching view, batch benchmark CSV, and PDF report export."""
from __future__ import annotations

import io
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.attributions import compute_attribution
from src.localization_ext import evaluate_lesion_localization
from src.metrics import compute_stability_metrics
from src.ocwar import apply_patch_mask_to_tensor, ocwar_explain, sample_patch_masks
from src.rollout import upsample_map


def compute_ece(y_true: Sequence[int], probs: np.ndarray, n_bins: int = 15) -> Dict:
    """Expected Calibration Error (ECE) over equal-width confidence bins in [0, 1]."""
    yt = np.asarray(y_true, dtype=int)
    pr = np.asarray(probs, dtype=np.float64)
    conf = pr.max(axis=1)
    pred = pr.argmax(axis=1)
    acc = (pred == yt).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    n = max(1, len(yt))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            b_acc = float(acc[in_bin].mean())
            b_conf = float(conf[in_bin].mean())
            ece += (cnt / n) * abs(b_acc - b_conf)
            bins.append({"bin_lo": float(lo), "bin_hi": float(hi), "count": cnt, "acc": b_acc, "conf": b_conf})
    return {"ece": float(ece), "n_bins": int(n_bins), "n": int(len(yt)), "bins": bins}


def compute_all_class_attributions(
    model: nn.Module,
    x: torch.Tensor,
    class_names: Sequence[str],
    method: str = "gradcam",
) -> Dict[str, np.ndarray]:
    """Generate class-conditional 224x224 attribution maps for every class index."""
    assert method in ("grad_rollout", "gradcam"), "Use 'grad_rollout' or 'gradcam' (plain rollout is class-agnostic)."
    maps = {}
    for idx, cname in enumerate(class_names):
        _, _, m224 = compute_attribution(model, x, method=method, target_class=idx)
        maps[cname] = m224
    return maps


def run_batch_benchmark(
    model_a: nn.Module,
    model_b: nn.Module,
    ds_a,
    ds_b,
    device: torch.device,
    max_images: Optional[int] = None,
    occ_frac: float = 0.40,
    ocwar_k: int = 5,
    lam: float = 0.5,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """Evaluate all methods on the test split and return per-image and mean/std summary tables."""
    n = len(ds_b) if max_images is None else min(len(ds_b), int(max_images))
    rows: List[Dict] = []

    for i in range(n):
        it_a, it_b = ds_a[i], ds_b[i]
        xa = it_a["image"].to(device)
        xb = it_b["image"].to(device)
        gt = it_b["mask"].numpy() if (it_b.get("has_nonempty_mask") and "mask" in it_b) else None
        vm = sample_patch_masks(1, 14, (occ_frac, occ_frac), rng=np.random.default_rng(seed + i))
        xa_o = apply_patch_mask_to_tensor(xa, vm, 16, 0.0)[0]
        xb_o = apply_patch_mask_to_tensor(xb, vm, 16, 0.0)[0]

        for label, mdl, x0, x1, meth in [
            ("A_rollout", model_a, xa, xa_o, "rollout"),
            ("A_grad_rollout", model_a, xa, xa_o, "grad_rollout"),
            ("A_gradcam", model_a, xa, xa_o, "gradcam"),
            ("B_rollout", model_b, xb, xb_o, "rollout"),
            ("B_grad_rollout", model_b, xb, xb_o, "grad_rollout"),
            ("B_gradcam", model_b, xb, xb_o, "gradcam"),
        ]:
            _, m0_14, m0_224 = compute_attribution(mdl, x0.unsqueeze(0), meth)
            _, m1_14, _ = compute_attribution(mdl, x1.unsqueeze(0), meth)
            st = compute_stability_metrics(m0_14, m1_14, top_k_frac=0.20)
            lx = evaluate_lesion_localization(m0_224, gt, top_k_frac=0.20)
            rows.append({
                "sample_id": it_b["sample_id"], "method": label,
                "spearman": st["spearman"], "topk_recall": st["topk_recall"],
                "iou_top20": lx["iou_top20"] if lx else np.nan,
                "pointing_game": lx["pointing_game"] if lx else np.nan,
                "energy_ratio": lx["energy_ratio"] if lx else np.nan,
            })

        oc0 = ocwar_explain(model_b, xb, k=ocwar_k, lam=lam, seed=seed + i)
        oc1 = ocwar_explain(model_b, xb_o, k=ocwar_k, lam=lam, seed=seed + 1000 + i)
        st_oc = compute_stability_metrics(oc0["score_map"], oc1["score_map"], top_k_frac=0.20)
        lx_oc = evaluate_lesion_localization(upsample_map(oc0["score_map"], 224), gt, top_k_frac=0.20)
        rows.append({
            "sample_id": it_b["sample_id"], "method": f"B_ocwar_lam{lam:.1f}",
            "spearman": st_oc["spearman"], "topk_recall": st_oc["topk_recall"],
            "iou_top20": lx_oc["iou_top20"] if lx_oc else np.nan,
            "pointing_game": lx_oc["pointing_game"] if lx_oc else np.nan,
            "energy_ratio": lx_oc["energy_ratio"] if lx_oc else np.nan,
        })

    per_img = pd.DataFrame(rows)
    metric_cols = ["spearman", "topk_recall", "iou_top20", "pointing_game", "energy_ratio"]
    summary = per_img.groupby("method")[metric_cols].agg(["mean", "std"]).reset_index()
    summary.columns = ["method"] + [f"{m}_{s}" for m, s in summary.columns[1:]]
    return {"per_image": per_img, "summary": summary}


def build_pdf_report(
    sample_id: str,
    settings: Dict,
    metrics_rows: List[Dict],
    fig_png_bytes: bytes,
) -> bytes:
    """Build a single-page PDF report embedding the comparison figure, settings, seed, and metrics."""
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(11.0, 8.5), facecolor="#ffffff")
        fig.text(0.05, 0.94, f"MAE-Rollout XAI Report  |  {sample_id}", fontsize=15, fontweight="bold", color="#111827")
        meta = "  ·  ".join(f"{k}={v}" for k, v in settings.items())
        fig.text(0.05, 0.905, meta, fontsize=8.2, color="#4b5563", family="monospace")

        ax_img = fig.add_axes([0.05, 0.36, 0.90, 0.52])
        ax_img.imshow(plt.imread(io.BytesIO(fig_png_bytes)))
        ax_img.axis("off")

        ax_tbl = fig.add_axes([0.05, 0.08, 0.90, 0.24])
        ax_tbl.axis("off")
        if metrics_rows:
            cols = list(metrics_rows[0].keys())
            vals = [[str(r.get(c, "")) for c in cols] for r in metrics_rows]
            tbl = ax_tbl.table(cellText=vals, colLabels=cols, loc="center", cellLoc="center")
            tbl.auto_set_font_size(False); tbl.set_fontsize(8.0); tbl.scale(1.0, 1.45)

        fig.text(0.05, 0.03, "Disclaimer: Investigative XAI research output only. Nothing here supports clinical diagnostic claims.",
                 fontsize=7.5, color="#991b1b")
        pdf.savefig(fig, facecolor="#ffffff")
        plt.close(fig)
    return buf.getvalue()


def verify_reporting_unit() -> None:
    """Synthetic unit checks for ECE bounds and valid PDF output bytes."""
    # Perfectly confident & correct -> ECE = 0.0
    yt = np.array([0, 1, 2])
    pr_ok = np.eye(3)
    assert np.isclose(compute_ece(yt, pr_ok)["ece"], 0.0)
    # Confidently wrong (prob=1.0 on wrong class) -> ECE = 1.0
    pr_bad = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=float)
    assert np.isclose(compute_ece(yt, pr_bad)["ece"], 1.0)
    # PDF magic bytes check
    dummy_buf = io.BytesIO()
    plt.figure(figsize=(2, 2)); plt.savefig(dummy_buf, format="png"); plt.close()
    pdf_bytes = build_pdf_report("test/1", {"seed": 42, "weights": "smoke"}, [{"metric": "ECE", "val": "0.000"}], dummy_buf.getvalue())
    assert pdf_bytes.startswith(b"%PDF-"), "Invalid PDF header!"
    print("[OK] Feature 9 reporting unit checks passed (ECE=0/1 bounds + valid PDF export).")
