"""Deliverable 7: Full MAE-XAI evaluation runner (val lambda selection, test tables, C2, C3, figures)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.data_prep import find_busi_root
from src.data_prep_brain import find_brain_image_root
from src.dataset_registry import get_class_names, get_dataset_spec
from src.dataset import BUSIDataset, build_transforms
from src.error_detector import evaluate_error_detection, topk_instability_score
from src.mae_inpainter import MAEInpainter
from src.metrics import (
    bootstrap_ci,
    compute_classification_metrics,
    compute_localization_metrics,
    compute_stability_metrics,
    deletion_insertion_curves,
    paired_wilcoxon,
)
from src.models import build_model
from src.ocwar import apply_patch_mask_to_tensor, apply_variance_penalty, ocwar_explain, sample_patch_masks
from src.plotting import (
    plot_c3_error_roc,
    plot_deletion_insertion_c2,
    plot_localization_curves,
    plot_progressive_occlusion,
    plot_qualitative_grid,
)
from src.rollout import attention_rollout, upsample_map
from src.utils import (
    DATA_RAW_DIR,
    DEFAULT_SEED,
    OUTPUT_CKPT_DIR,
    OUTPUT_DATA_DIR,
    OUTPUT_RES_DIR,
    get_device,
    save_json,
    set_seed,
)

LAMBDA_GRID = [0.0, 0.1, 0.5, 1.0]
OCC_LEVELS = [0.20, 0.40, 0.60, 0.70]
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def load_trained_model(kind: str, ckpt_path: Optional[Path], device: torch.device, allow_pretrained: bool = False, num_classes: int = 3):
    model = build_model(kind, num_classes=num_classes, pretrained=True).to(device)
    if ckpt_path is not None and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        print(f"Loaded {kind} checkpoint: {ckpt_path} (ep={ck.get('epoch')}, val_f1={ck.get('best_val_f1', float('nan')):.4f})")
    elif allow_pretrained:
        print(f"[SMOKE] No checkpoint at {ckpt_path}; using pretrained weights for smoke test.")
    else:
        raise FileNotFoundError(
            f"Missing fine-tuned checkpoint: {ckpt_path}. Run run_finetune.py on GPU first (or pass --smoke-test)."
        )
    model.eval()
    return model


def bootstrap_cls_cis(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int, seed: int, num_classes: int = 3) -> Dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, f1s, aucs = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_prob[idx]
        accs.append(float(accuracy_score(yt, yp.argmax(1))))
        f1s.append(float(f1_score(yt, yp.argmax(1), average="macro", zero_division=0)))
        if len(np.unique(yt)) == num_classes:
            aucs.append(float(roc_auc_score(yt, yp, multi_class="ovr", average="macro", labels=list(range(num_classes)))))
    def _pack(vals):
        a = np.asarray(vals, dtype=np.float64)
        return {"ci_lo": float(np.percentile(a, 2.5)), "ci_hi": float(np.percentile(a, 97.5))} if len(a) else {"ci_lo": float("nan"), "ci_hi": float("nan")}
    return {"accuracy_ci": _pack(accs), "macro_f1_ci": _pack(f1s), "macro_roc_auc_ovr_ci": _pack(aucs)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["busi", "brain_mri"], default="busi")
    parser.add_argument("--ckpt-a", type=Path, default=None)
    parser.add_argument("--ckpt-b", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--k-val", type=int, default=5)
    parser.add_argument("--k-test", type=int, default=10)
    parser.add_argument("--n-faith-steps", type=int, default=14)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--skip-mae-fill", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    spec = get_dataset_spec(args.dataset)
    out_dir = args.out_dir or (spec.smoke_results_dir if args.smoke_test else spec.results_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        args.ckpt_a = args.ckpt_a or (spec.ckpt_dir / "model_a_smoke" / "best.pt")
        args.ckpt_b = args.ckpt_b or (spec.ckpt_dir / "model_b_smoke" / "best.pt")
        args.k_val, args.k_test, args.n_faith_steps, args.n_boot = 3, 3, 4, 100
    else:
        args.ckpt_a = args.ckpt_a or (spec.ckpt_dir / "model_a" / "best.pt")
        args.ckpt_b = args.ckpt_b or (spec.ckpt_dir / "model_b" / "best.pt")

    df = pd.read_csv(spec.manifest_csv)
    class_names = get_class_names(spec, df)
    num_classes = len(class_names)
    busi_root = find_busi_root(spec.raw_dir) if args.dataset == "busi" else find_brain_image_root(spec.raw_dir)
    assert busi_root is not None, f"Images missing under {spec.raw_dir}"
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if args.smoke_test:
        val_df = pd.concat([val_df[val_df["has_nonempty_mask"]].head(3), val_df[~val_df["has_nonempty_mask"]].head(1)]).reset_index(drop=True)
        test_df = pd.concat([test_df[test_df["has_nonempty_mask"]].head(4), test_df[~test_df["has_nonempty_mask"]].head(2)]).reset_index(drop=True)

    model_a = load_trained_model("model_a", args.ckpt_a, device, allow_pretrained=args.smoke_test, num_classes=num_classes)
    model_b = load_trained_model("model_b", args.ckpt_b, device, allow_pretrained=args.smoke_test, num_classes=num_classes)
    mean_a, std_a = model_a.get_norm_stats()
    mean_b, std_b = model_b.get_norm_stats()

    ds_val_b = BUSIDataset(val_df, busi_root, transform=build_transforms(224, mean_b, std_b, False), return_mask=True, split_name="val")
    ds_tst_a = BUSIDataset(test_df, busi_root, transform=build_transforms(224, mean_a, std_a, False), return_mask=True, split_name="test")
    ds_tst_b = BUSIDataset(test_df, busi_root, transform=build_transforms(224, mean_b, std_b, False), return_mask=True, split_name="test")
    ds_tst_raw = BUSIDataset(test_df, busi_root, transform=build_transforms(224, (0, 0, 0), (1, 1, 1), False), return_mask=True, split_name="test")

    # ------------------------------------------------------------------
    # Stage A: Validation-only OC-WAR lambda selection + C3 val baseline
    # ------------------------------------------------------------------
    print(f"\n[Stage A] Running OC-WAR (K={args.k_val}) on VAL ({len(val_df)} images)...")
    val_probs_b, val_inst_b = [], []
    val_dice_by_lam = {str(l): [] for l in LAMBDA_GRID}
    for i in range(len(ds_val_b)):
        it = ds_val_b[i]
        xb = it["image"].to(device)
        oc = ocwar_explain(model_b, xb, k=args.k_val, lam=0.5, seed=args.seed + i)
        with torch.no_grad():
            pr = torch.softmax(model_b(xb.unsqueeze(0)), dim=-1)[0].cpu().numpy()
        val_probs_b.append(pr)
        val_inst_b.append(topk_instability_score(oc["r_bar_raw"], oc["var_map"], top_k_frac=0.20))
        if it["has_nonempty_mask"]:
            gt = it["mask"].numpy()
            for l in LAMBDA_GRID:
                sm = apply_variance_penalty(oc["r_bar_raw"], oc["var_map"], lam=l, normalize=True)
                loc = compute_localization_metrics(upsample_map(sm, 224), gt, topk_fracs=(0.20,), thresholds=(0.5,))
                val_dice_by_lam[str(l)].append(loc["topk"]["20pct"]["dice"])

    val_lam_table = {k: float(np.mean(v)) for k, v in val_dice_by_lam.items() if len(v) > 0}
    if val_lam_table:
        best_lam = float(max(val_lam_table.keys(), key=lambda k: val_lam_table[k]))
        print(f"Val Dice@20% by lambda: {val_lam_table} -> selected lambda={best_lam}")
    else:
        best_lam = 0.5
        print("[INFO] No non-empty val masks found; using default lambda=0.5.")

    # ------------------------------------------------------------------
    # Stage B: Test predictions, maps, stability, localization, C2, C3
    # ------------------------------------------------------------------
    print(f"\n[Stage B] Evaluating TEST ({len(test_df)} images, K={args.k_test})...")
    y_true = test_df["label"].to_numpy(dtype=int)
    has_mask = test_df["has_nonempty_mask"].to_numpy(dtype=bool)
    probs_a, probs_b, inst_tst_b = [], [], []
    orig_maps = {"E1_model_a_rollout": [], "E2_model_b_rollout": [], "E3_model_b_ocwar": [], "E3_ablation_mean": []}
    loc_raw = {m: {"pointing_game": [], "topk": {p: {"iou": [], "dice": []} for p in ("10pct", "20pct", "30pct")},
                   "threshold_sweep": {f"{t:.1f}": {"iou": [], "dice": []} for t in THRESHOLDS}} for m in orig_maps}
    stab_raw = {m: {f"{int(p*100)}pct": {"spearman": [], "topk_recall": [], "topk_jaccard": [], "same_pred": [], "abs_conf_delta": []}
                    for p in OCC_LEVELS} for m in orig_maps}
    qual_items = []
    inpainter = None if args.skip_mae_fill else MAEInpainter("facebook/vit-mae-base", device=device)
    fills = ["mean", "blur"] if args.skip_mae_fill else ["mean", "blur", "mae_inpaint"]
    faith_methods = list(orig_maps.keys()) + ["random"]
    faith_del_aucs = {f: {m: [] for m in faith_methods} for f in fills}
    faith_ins_aucs = {f: {m: [] for m in faith_methods} for f in fills}
    faith_del_curves = {f: {m: [] for m in faith_methods} for f in fills}
    faith_ins_curves = {f: {m: [] for m in faith_methods} for f in fills}
    fracs_ref = None

    for i in range(len(test_df)):
        xa = ds_tst_a[i]["image"].to(device)
        xb = ds_tst_b[i]["image"].to(device)
        gt = ds_tst_b[i]["mask"].numpy()
        with torch.no_grad():
            lga, rma = attention_rollout(model_a, xa.unsqueeze(0), normalize=True)
            pra = torch.softmax(lga, dim=-1)[0].cpu().numpy()
        ocb = ocwar_explain(model_b, xb, k=args.k_test, lam=best_lam, seed=args.seed + 1000 + i)
        with torch.no_grad():
            prb = torch.softmax(model_b(xb.unsqueeze(0)), dim=-1)[0].cpu().numpy()

        probs_a.append(pra); probs_b.append(prb)
        inst_tst_b.append(topk_instability_score(ocb["r_bar_raw"], ocb["var_map"], top_k_frac=0.20))

        e1 = rma[0].cpu().numpy()
        e2 = ocb["orig_map"]
        e3 = ocb["score_map"]
        e3_mean = ocb["mean_only_map"]
        cur_maps = {"E1_model_a_rollout": e1, "E2_model_b_rollout": e2, "E3_model_b_ocwar": e3, "E3_ablation_mean": e3_mean}
        for m, mp in cur_maps.items():
            orig_maps[m].append(mp)

        # Localization (lesion images only!)
        if has_mask[i]:
            for m, mp in cur_maps.items():
                lm = compute_localization_metrics(upsample_map(mp, 224), gt, thresholds=THRESHOLDS)
                loc_raw[m]["pointing_game"].append(lm["pointing_game"])
                for p in ("10pct", "20pct", "30pct"):
                    loc_raw[m]["topk"][p]["iou"].append(lm["topk"][p]["iou"])
                    loc_raw[m]["topk"][p]["dice"].append(lm["topk"][p]["dice"])
                for tk in lm["threshold_sweep"]:
                    loc_raw[m]["threshold_sweep"][tk]["iou"].append(lm["threshold_sweep"][tk]["iou"])
                    loc_raw[m]["threshold_sweep"][tk]["dice"].append(lm["threshold_sweep"][tk]["dice"])

        # Stability across progressive occlusion (same random mask for A & B at each level!)
        e1_occ40 = e2_occ40 = e3_occ40 = img_occ40 = None
        for p in OCC_LEVELS:
            tag = f"{int(p*100)}pct"
            rng_p = np.random.default_rng(args.seed + 5000 + i * 10 + int(p * 100))
            vm = sample_patch_masks(1, 14, (p, p), rng=rng_p)
            xa_occ = apply_patch_mask_to_tensor(xa, vm, 16, 0.0)[0]
            xb_occ = apply_patch_mask_to_tensor(xb, vm, 16, 0.0)[0]
            with torch.no_grad():
                lga_o, rma_o = attention_rollout(model_a, xa_occ.unsqueeze(0), normalize=True)
                pra_o = torch.softmax(lga_o, dim=-1)[0].cpu().numpy()
                prb_o = torch.softmax(model_b(xb_occ.unsqueeze(0)), dim=-1)[0].cpu().numpy()
            ocb_o = ocwar_explain(model_b, xb_occ, k=args.k_test, lam=best_lam, seed=args.seed + 9000 + i)
            occ_maps = {
                "E1_model_a_rollout": (rma_o[0].cpu().numpy(), pra, pra_o),
                "E2_model_b_rollout": (ocb_o["orig_map"], prb, prb_o),
                "E3_model_b_ocwar": (ocb_o["score_map"], prb, prb_o),
                "E3_ablation_mean": (ocb_o["mean_only_map"], prb, prb_o),
            }
            for m, (mo, po, pc) in occ_maps.items():
                st = compute_stability_metrics(cur_maps[m], mo, po, pc, top_k_frac=0.20)
                for sk in ("spearman", "topk_recall", "topk_jaccard", "same_pred", "abs_conf_delta"):
                    stab_raw[m][tag][sk].append(st[sk])
            if abs(p - 0.40) < 1e-6 and has_mask[i] and len(qual_items) < 4:
                e1_occ40 = occ_maps["E1_model_a_rollout"][0]
                e2_occ40 = occ_maps["E2_model_b_rollout"][0]
                e3_occ40 = occ_maps["E3_model_b_ocwar"][0]
                img_occ40 = apply_patch_mask_to_tensor(ds_tst_raw[i]["image"], vm, 16, 0.5)[0][0].numpy()

        if e1_occ40 is not None:
            qual_items.append({
                "sample_id": test_df.at[i, "sample_id"],
                "img": ds_tst_raw[i]["image"][0].numpy(),
                "img_occ": img_occ40,
                "mask": gt,
                "e1_orig": e1, "e1_occ": e1_occ40,
                "e2_orig": e2, "e2_occ": e2_occ40,
                "e3_orig": e3, "e3_occ": e3_occ40,
            })

        # Faithfulness / C2 (same MAE inpainter for Model A & Model B)
        tca, tcb = int(pra.argmax()), int(prb.argmax())
        rand_order = np.random.default_rng(args.seed + 7000 + i).permutation(196)
        for fill in fills:
            rfn_a = inpainter.make_render_fn(mean_a, std_a) if fill == "mae_inpaint" else None
            rfn_b = inpainter.make_render_fn(mean_b, std_b) if fill == "mae_inpaint" else None
            fs = "mean" if fill == "mae_inpaint" else fill
            specs = [
                ("E1_model_a_rollout", model_a, xa, e1, tca, rfn_a, None),
                ("E2_model_b_rollout", model_b, xb, e2, tcb, rfn_b, None),
                ("E3_model_b_ocwar", model_b, xb, e3, tcb, rfn_b, None),
                ("E3_ablation_mean", model_b, xb, e3_mean, tcb, rfn_b, None),
                ("random", model_b, xb, e2, tcb, rfn_b, rand_order),
            ]
            for m, mdl, x_in, mp, tc, rfn, pord in specs:
                fr = deletion_insertion_curves(mdl, x_in, mp, tc, fill_strategy=fs, n_steps=args.n_faith_steps,
                                               custom_render_fn=rfn, patch_order=pord, chunk_size=8)
                fracs_ref = fr["fracs"].tolist()
                faith_del_aucs[fill][m].append(fr["deletion_auc"])
                faith_ins_aucs[fill][m].append(fr["insertion_auc"])
                faith_del_curves[fill][m].append(fr["deletion_curve"])
                faith_ins_curves[fill][m].append(fr["insertion_curve"])

        if (i + 1) % 10 == 0 or i + 1 == len(test_df):
            print(f"  processed {i+1}/{len(test_df)} test images")

    probs_a_arr = np.asarray(probs_a)
    probs_b_arr = np.asarray(probs_b)

    # Summarize with bootstrap 95% CIs
    cls_summary = {
        "model_a": {**compute_classification_metrics(y_true, probs_a_arr, num_classes=num_classes), **bootstrap_cls_cis(y_true, probs_a_arr, args.n_boot, args.seed, num_classes=num_classes)},
        "model_b": {**compute_classification_metrics(y_true, probs_b_arr, num_classes=num_classes), **bootstrap_cls_cis(y_true, probs_b_arr, args.n_boot, args.seed, num_classes=num_classes)},
    }
    stab_summary = {
        m: {tag: {sk: bootstrap_ci(vals, n_boot=args.n_boot, seed=args.seed) for sk, vals in sd.items()}
            for tag, sd in md.items()}
        for m, md in stab_raw.items()
    }
    loc_summary = {
        m: {
            "pointing_game": bootstrap_ci(ld["pointing_game"], n_boot=args.n_boot, seed=args.seed),
            "topk": {p: {k: bootstrap_ci(ld["topk"][p][k], n_boot=args.n_boot, seed=args.seed) for k in ("iou", "dice")} for p in ("10pct", "20pct", "30pct")},
            "threshold_sweep": {t: {k: bootstrap_ci(ld["threshold_sweep"][t][k], n_boot=args.n_boot, seed=args.seed) for k in ("iou", "dice")} for t in ld["threshold_sweep"]},
        }
        for m, ld in loc_raw.items()
    }
    faith_summary = {}
    for fill in fills:
        faith_summary[fill] = {
            "aucs": {
                m: {
                    "deletion_auc": bootstrap_ci(faith_del_aucs[fill][m], n_boot=args.n_boot, seed=args.seed),
                    "insertion_auc": bootstrap_ci(faith_ins_aucs[fill][m], n_boot=args.n_boot, seed=args.seed),
                } for m in faith_methods
            },
            "curves": {
                m: {
                    "fracs": fracs_ref,
                    "deletion_mean": np.mean(faith_del_curves[fill][m], axis=0).tolist(),
                    "insertion_mean": np.mean(faith_ins_curves[fill][m], axis=0).tolist(),
                } for m in faith_methods
            },
            "wilcoxon_del": {
                "E2_vs_E1": paired_wilcoxon(faith_del_aucs[fill]["E1_model_a_rollout"], faith_del_aucs[fill]["E2_model_b_rollout"]),
                "E3_vs_E2": paired_wilcoxon(faith_del_aucs[fill]["E2_model_b_rollout"], faith_del_aucs[fill]["E3_model_b_ocwar"]),
                "E3_vs_mean_ablation": paired_wilcoxon(faith_del_aucs[fill]["E3_ablation_mean"], faith_del_aucs[fill]["E3_model_b_ocwar"]),
            },
            "ranking_del_lower_better": sorted(faith_methods, key=lambda m: float(np.mean(faith_del_aucs[fill][m]))),
            "ranking_ins_higher_better": sorted(faith_methods, key=lambda m: -float(np.mean(faith_ins_aucs[fill][m]))),
        }

    # Paired Wilcoxon tests for headline localization & stability@40%
    wilcoxon_headline = {
        "loc_dice_top20": {
            "E2_vs_E1": paired_wilcoxon(loc_raw["E1_model_a_rollout"]["topk"]["20pct"]["dice"], loc_raw["E2_model_b_rollout"]["topk"]["20pct"]["dice"]),
            "E3_vs_E2": paired_wilcoxon(loc_raw["E2_model_b_rollout"]["topk"]["20pct"]["dice"], loc_raw["E3_model_b_ocwar"]["topk"]["20pct"]["dice"]),
            "E3_vs_mean_ablation": paired_wilcoxon(loc_raw["E3_ablation_mean"]["topk"]["20pct"]["dice"], loc_raw["E3_model_b_ocwar"]["topk"]["20pct"]["dice"]),
        },
        "stab_40pct_spearman": {
            "E2_vs_E1": paired_wilcoxon(stab_raw["E1_model_a_rollout"]["40pct"]["spearman"], stab_raw["E2_model_b_rollout"]["40pct"]["spearman"]),
            "E3_vs_E2": paired_wilcoxon(stab_raw["E2_model_b_rollout"]["40pct"]["spearman"], stab_raw["E3_model_b_ocwar"]["40pct"]["spearman"]),
            "E3_vs_mean_ablation": paired_wilcoxon(stab_raw["E3_ablation_mean"]["40pct"]["spearman"], stab_raw["E3_model_b_ocwar"]["40pct"]["spearman"]),
        },
    }

    c3_summary = evaluate_error_detection(
        y_true_test=y_true, probs_test=probs_b_arr, inst_test=np.asarray(inst_tst_b),
        probs_val=np.asarray(val_probs_b), inst_val=np.asarray(val_inst_b),
        n_boot=args.n_boot, seed=args.seed,
    )

    summary = {
        "dataset": args.dataset,
        "class_names": class_names,
        "is_smoke_test": bool(args.smoke_test),
        "val_lambda_table": val_lam_table,
        "selected_lambda": best_lam,
        "n_test_total": int(len(test_df)),
        "n_test_lesion": int(has_mask.sum()),
        "classification": cls_summary,
        "stability": stab_summary,
        "localization": loc_summary,
        "faithfulness_c2": faith_summary,
        "wilcoxon": wilcoxon_headline,
        "error_detection_c3": c3_summary,
        "disclaimer": "Heatmaps and metrics are investigative research tools; nothing supports clinical diagnostic claims.",
    }
    save_json(summary, out_dir / "summary.json")

    plot_progressive_occlusion(stab_summary, OCC_LEVELS, fig_dir / "fig_progressive_occlusion.png")
    if has_mask.sum() > 0:
        plot_localization_curves(loc_summary, fig_dir / "fig_localization_curves.png")
    plot_deletion_insertion_c2(faith_summary, fills, fig_dir / "fig_deletion_insertion_c2.png")
    plot_qualitative_grid(qual_items, fig_dir / "fig_qualitative_grid.png")
    plot_c3_error_roc(c3_summary, fig_dir / "fig_c3_error_roc.png")

    print(f"\n[DONE] Saved summary.json & 5 figures -> {out_dir}")


if __name__ == "__main__":
    main()
