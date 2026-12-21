"""Deliverable 7: Clean matplotlib figure builders for MAE-XAI results."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.rollout import upsample_map

COLORS = {
    "E1_model_a_rollout": "#1f77b4",
    "E2_model_b_rollout": "#ff7f0e",
    "E3_model_b_ocwar": "#2ca02c",
    "E3_ablation_mean": "#9467bd",
    "random": "#7f7f7f",
}
LABELS = {
    "E1_model_a_rollout": "E1: Model A Rollout",
    "E2_model_b_rollout": "E2: Model B Rollout",
    "E3_model_b_ocwar": "E3: Model B OC-WAR",
    "E3_ablation_mean": "Ablation: Mean (λ=0)",
    "random": "Random order",
}


def plot_progressive_occlusion(stability_summary: Dict, occ_levels: List[float], out_path: Path) -> None:
    """Plot explanation consistency (Spearman, Top-20% overlap) vs. prediction consistency."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    pcts = [int(round(p * 100)) for p in occ_levels]
    panels = [
        ("spearman", "Spearman Rank Correlation", "Corr (higher = more stable)"),
        ("topk_recall", "Top-20% Patch Overlap", "Overlap (higher = more stable)"),
        ("same_pred", "Prediction Consistency", "Same Pred Rate"),
    ]
    for ax, (metric, title, ylabel) in zip(axes, panels):
        for method, lvl_dict in stability_summary.items():
            means = [lvl_dict[f"{p}pct"][metric]["estimate"] for p in pcts]
            lo = [lvl_dict[f"{p}pct"][metric]["ci_lo"] for p in pcts]
            hi = [lvl_dict[f"{p}pct"][metric]["ci_hi"] for p in pcts]
            c = COLORS.get(method, "#333333")
            ax.plot(pcts, means, marker="o", color=c, label=LABELS.get(method, method), linewidth=2)
            ax.fill_between(pcts, lo, hi, color=c, alpha=0.14)
        ax.set_title(title)
        ax.set_xlabel("Occluded patches (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(pcts)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="best")
    plt.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_localization_curves(loc_summary: Dict, out_path: Path) -> None:
    """Threshold-sweep IoU/Dice curves plus Pointing Game & Top-20% Dice bar chart."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    thresholds = sorted(float(t) for t in next(iter(loc_summary.values()))["threshold_sweep"].keys())
    for method, d in loc_summary.items():
        c = COLORS.get(method, "#333333")
        lbl = LABELS.get(method, method)
        ious = [d["threshold_sweep"][f"{t:.1f}"]["iou"]["estimate"] for t in thresholds]
        dices = [d["threshold_sweep"][f"{t:.1f}"]["dice"]["estimate"] for t in thresholds]
        axes[0].plot(thresholds, ious, marker="o", color=c, label=lbl)
        axes[1].plot(thresholds, dices, marker="o", color=c, label=lbl)
    axes[0].set_title("IoU vs Threshold"); axes[0].set_xlabel("Threshold"); axes[0].set_ylabel("IoU"); axes[0].grid(alpha=0.3)
    axes[1].set_title("Dice vs Threshold"); axes[1].set_xlabel("Threshold"); axes[1].set_ylabel("Dice"); axes[1].grid(alpha=0.3)

    methods = list(loc_summary.keys())
    x = np.arange(len(methods))
    w = 0.35
    pg = [loc_summary[m]["pointing_game"]["estimate"] for m in methods]
    d20 = [loc_summary[m]["topk"]["20pct"]["dice"]["estimate"] for m in methods]
    axes[2].bar(x - w / 2, pg, width=w, label="Pointing Game", color="#1f77b4")
    axes[2].bar(x + w / 2, d20, width=w, label="Dice @ Top-20%", color="#2ca02c")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([LABELS.get(m, m).replace(": ", "\n") for m in methods], fontsize=8)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("Fixed-Budget Summary (lesion test)")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_deletion_insertion_c2(faith_summary: Dict, fills: List[str], out_path: Path) -> None:
    """2 x N_fills grid comparing Deletion & Insertion curves across mean, blur, and MAE inpaint."""
    fig, axes = plt.subplots(2, len(fills), figsize=(4.5 * len(fills), 7.2), squeeze=False)
    for col, fill in enumerate(fills):
        for method, fdict in faith_summary[fill]["curves"].items():
            fracs = fdict["fracs"]
            c = COLORS.get(method, "#333333")
            ls = "--" if method == "random" else "-"
            lbl = LABELS.get(method, method)
            axes[0, col].plot(fracs, fdict["deletion_mean"], color=c, linestyle=ls, label=lbl, linewidth=2)
            axes[1, col].plot(fracs, fdict["insertion_mean"], color=c, linestyle=ls, label=lbl, linewidth=2)
        axes[0, col].set_title(f"Deletion ({fill}) — lower AUC better")
        axes[1, col].set_title(f"Insertion ({fill}) — higher AUC better")
        for r in (0, 1):
            axes[r, col].set_xlabel("Fraction of patches")
            axes[r, col].set_ylabel("Target class prob.")
            axes[r, col].set_ylim(-0.02, 1.02)
            axes[r, col].grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8, loc="best")
    plt.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_qualitative_grid(items: List[Dict], out_path: Path) -> None:
    """Grid showing Original, GT Mask, and E1/E2/E3 maps on original vs 40% occluded images."""
    n = len(items)
    if n == 0:
        return
    cols = 8
    fig, axes = plt.subplots(n, cols, figsize=(2.6 * cols, 2.7 * n), squeeze=False)
    titles = [
        "Original", "GT Mask\n(eval only)",
        "E1: Orig", "E1: Occ 40%",
        "E2: Orig", "E2: Occ 40%",
        "E3: Orig", "E3: Occ 40%",
    ]
    for r, it in enumerate(items):
        img = it["img"]
        panels = [
            (img, None, None),
            (img, it["mask"], "Reds"),
            (img, upsample_map(it["e1_orig"]), "jet"),
            (it["img_occ"], upsample_map(it["e1_occ"]), "jet"),
            (img, upsample_map(it["e2_orig"]), "jet"),
            (it["img_occ"], upsample_map(it["e2_occ"]), "jet"),
            (img, upsample_map(it["e3_orig"]), "jet"),
            (it["img_occ"], upsample_map(it["e3_occ"]), "jet"),
        ]
        for c, (base, ov, cmap) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(base, cmap="gray")
            if ov is not None:
                ax.imshow(ov, cmap=cmap, alpha=0.45)
            if r == 0:
                ax.set_title(titles[c], fontsize=9)
            if c == 0:
                ax.set_ylabel(it["sample_id"], fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_c3_error_roc(c3_res: Dict, out_path: Path) -> None:
    """ROC curves comparing OC-WAR instability vs max-softmax, entropy, and combo."""
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    name_map = {
        "instability_topk_var": "OC-WAR Top-20% Var",
        "one_minus_max_softmax": "1 - Max Softmax",
        "predictive_entropy": "Predictive Entropy",
        "combo_inst_plus_msp": "Combo (Var + MSP)",
    }
    curves = c3_res.get("roc_curves", {})
    if curves:
        for k, rc in curves.items():
            auc = c3_res["aurocs"][k]["estimate"]
            ax.plot(rc["fpr"], rc["tpr"], linewidth=2, label=f"{name_map.get(k, k)} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance (0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"C3 Error Detection ROC (n={c3_res['n_test']}, errors={c3_res['n_errors']})")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
