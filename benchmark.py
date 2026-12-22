"""Problems 3 & 4: Statistical multi-seed BUSI benchmark for E1, E2, E3 (+ faithfulness & artifact score).

Evaluates across the test split (up to N=100 images), 5 mask seeds, occlusion levels 20/40/60%,
computing mean +/- std, 95% bootstrap CIs (1000 resamples), and paired Wilcoxon signed-rank tests
for E3 vs E2 and E1 vs E2. Strictly never labels a difference "improved" unless the 95% CI excludes 0.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.artifact_detector import artifact_report, auto_crop_borders_and_bars
from src.data_prep import find_busi_root
from src.dataset import build_transforms
from src.faithfulness import run_faithfulness_eval
from src.metrics import bootstrap_ci, compute_stability_metrics, paired_wilcoxon
from src.models import build_model
from src.ocwar import apply_patch_mask_to_tensor, ocwar_explain, sample_patch_masks
from src.rollout import attention_rollout, upsample_map
from src.utils import DATA_RAW_DIR, DEFAULT_SEED, OUTPUT_CKPT_DIR, OUTPUT_DATA_DIR, PROJECT_ROOT, get_device, save_json, set_seed

OCC_LEVELS = (0.20, 0.40, 0.60)
MASK_SEEDS = (42, 43, 44, 45, 46)


def _find_ckpt(kind: str, allow_smoke: bool) -> Tuple[Path, str]:
    cands = (
        [PROJECT_ROOT / "checkpoints" / ("sup_vit_busi.pth" if kind == "model_a" else "mae_vit_busi.pth"),
         OUTPUT_CKPT_DIR / kind / "best.pt"]
    )
    for c in cands:
        if c.exists():
            return c, "full"
    if allow_smoke:
        s = OUTPUT_CKPT_DIR / f"{kind}_smoke" / "best.pt"
        if s.exists():
            return s, "smoke"
    raise FileNotFoundError(f"Missing real checkpoint for {kind}. Run train_busi.py first (or pass --smoke-test).")


def _verdict_from_ci(diff_ci: Dict[str, float], higher_is_better: bool = True) -> str:
    lo, hi = diff_ci["ci_lo"], diff_ci["ci_hi"]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "insufficient_data"
    if lo > 0.0:
        return "improved" if higher_is_better else "worse"
    if hi < 0.0:
        return "worse" if higher_is_better else "improved"
    return "no significant difference"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-images", type=int, default=100)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--ocwar-k", type=int, default=5)
    parser.add_argument("--lam", type=float, default=0.5)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--no-crop", action="store_true")
    parser.add_argument("--skip-faithfulness", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--resume", action="store_true", help="Resume from results/benchmark_partial.csv")
    args = parser.parse_args()

    torch.set_num_threads(os.cpu_count() or 1)
    set_seed(args.seed, deterministic=True)
    device = get_device()
    crop_on = not args.no_crop

    out_dir = PROJECT_ROOT / ("results_smoke" if args.smoke_test else "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    n_imgs = 3 if args.smoke_test else args.max_images
    seeds = MASK_SEEDS[: (2 if args.smoke_test else args.n_seeds)]
    occs = (0.40,) if args.smoke_test else OCC_LEVELS
    k_val = 3 if args.smoke_test else args.ocwar_k
    n_boot = 200 if args.smoke_test else args.n_boot
    faith_step = 20 if args.smoke_test else 5

    ckpt_a, tier_a = _find_ckpt("model_a", args.smoke_test)
    ckpt_b, tier_b = _find_ckpt("model_b", args.smoke_test)

    ma = build_model("model_a", num_classes=3, pretrained=False).to(device)
    mb = build_model("model_b", num_classes=3, pretrained=False).to(device)
    ma.load_state_dict(torch.load(ckpt_a, map_location=device, weights_only=False)["model"], strict=True)
    mb.load_state_dict(torch.load(ckpt_b, map_location=device, weights_only=False)["model"], strict=True)
    ma.eval(); mb.eval()
    na, nb = ma.get_norm_stats(), mb.get_norm_stats()

    df = pd.read_csv(OUTPUT_DATA_DIR / "busi_manifest.csv")
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if len(test_df) > n_imgs:
        idx = np.random.default_rng(args.seed).choice(len(test_df), size=n_imgs, replace=False)
        test_df = test_df.iloc[sorted(idx)].reset_index(drop=True)
    busi_root = find_busi_root(DATA_RAW_DIR)

    partial_path = out_dir / "benchmark_partial.csv"
    rows: List[Dict] = []
    done_ids = set()
    if args.resume and partial_path.exists():
        prev_df = pd.read_csv(partial_path)
        rows = prev_df.to_dict("records")
        done_ids = set(prev_df["sample_id"].astype(str).unique())
        print(f"Resuming from {partial_path}: {len(done_ids)} images already completed.", flush=True)
    for i, row in test_df.iterrows():
        if str(row["sample_id"]) in done_ids:
            continue
        with Image.open(busi_root / row["image_rel_path"]) as im:
            raw_gray = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
        if crop_on:
            img_01, _, _ = auto_crop_borders_and_bars(raw_gray, out_size=224)
        else:
            img_01 = np.asarray(Image.fromarray((raw_gray * 255).astype(np.uint8)).resize((224, 224), Image.BICUBIC), dtype=np.float32) / 255.0

        pil_rgb = Image.merge("RGB", (Image.fromarray(np.clip(img_01 * 255, 0, 255).round().astype(np.uint8)),) * 3)
        xa = build_transforms(224, na[0], na[1], False)(pil_rgb).to(device)
        xb = build_transforms(224, nb[0], nb[1], False)(pil_rgb).to(device)

        with torch.no_grad():
            lga, rma = attention_rollout(ma, xa.unsqueeze(0), normalize=True)
            pra = torch.softmax(lga, -1)[0].cpu().numpy()
        e1_0 = rma[0].cpu().numpy()
        oc_0 = ocwar_explain(mb, xb, k=k_val, lam=args.lam, seed=args.seed + i)
        with torch.no_grad():
            prb = torch.softmax(mb(xb.unsqueeze(0)), -1)[0].cpu().numpy()
        e2_0, e3_0 = oc_0["orig_map"], oc_0["score_map"]

        # Per-image faithfulness (deletion mean fill, insertion blur fill)
        faith_by_m = {}
        if not args.skip_faithfulness:
            for mk, mdl, xin, mp, tc in [
                ("E1", ma, xa, e1_0, int(pra.argmax())),
                ("E2", mb, xb, e2_0, int(prb.argmax())),
                ("E3", mb, xb, e3_0, int(prb.argmax())),
            ]:
                faith_by_m[mk] = run_faithfulness_eval(mdl, xin, mp, tc, del_fill="mean", ins_fill="blur", step_pct=faith_step, chunk_size=11)

        art_by_m = {
            "E1": artifact_report(upsample_map(e1_0, 224), img_01)["combined_pct"],
            "E2": artifact_report(upsample_map(e2_0, 224), img_01)["combined_pct"],
            "E3": artifact_report(upsample_map(e3_0, 224), img_01)["combined_pct"],
        }

        for occ in occs:
            for ms in seeds:
                vm = sample_patch_masks(1, 14, (occ, occ), base_seed=int(ms) + i * 100)
                xa_o = apply_patch_mask_to_tensor(xa, vm, 16, 0.0)[0]
                xb_o = apply_patch_mask_to_tensor(xb, vm, 16, 0.0)[0]
                with torch.no_grad():
                    lga_o, rma_o = attention_rollout(ma, xa_o.unsqueeze(0), normalize=True)
                    pra_o = torch.softmax(lga_o, -1)[0].cpu().numpy()
                    prb_o = torch.softmax(mb(xb_o.unsqueeze(0)), -1)[0].cpu().numpy()
                e1_o = rma_o[0].cpu().numpy()
                oc_o = ocwar_explain(mb, xb_o, k=k_val, lam=args.lam, seed=int(ms) + 5000 + i * 100)
                for mk, m0, m1, p0, p1 in [
                    ("E1", e1_0, e1_o, pra, pra_o),
                    ("E2", e2_0, oc_o["orig_map"], prb, prb_o),
                    ("E3", e3_0, oc_o["score_map"], prb, prb_o),
                ]:
                    st = compute_stability_metrics(m0, m1, p0, p1, top_k_frac=0.20)
                    fr = faith_by_m.get(mk, {})
                    rows.append({
                        "sample_id": row["sample_id"],
                        "method": mk,
                        "occ_pct": int(round(occ * 100)),
                        "mask_seed": int(ms),
                        "spearman": st["spearman"],
                        "topk_recall": st["topk_recall"],
                        "artifact_pct": art_by_m[mk],
                        "del_auc": fr.get("del_auc", np.nan),
                        "del_aopc": fr.get("del_aopc", np.nan),
                        "ins_auc": fr.get("ins_auc", np.nan),
                        "ins_aopc": fr.get("ins_aopc", np.nan),
                    })
        pd.DataFrame(rows).to_csv(partial_path, index=False)
        print(f"  benchmarked {i+1}/{len(test_df)}: {row['sample_id']}", flush=True)

    df_out = pd.DataFrame(rows)
    csv_path = out_dir / "benchmark.csv"
    df_out.to_csv(csv_path, index=False)
    if partial_path.exists():
        partial_path.unlink()

    # Aggregate per-image means first for valid paired Wilcoxon tests across images
    img_avg = df_out.groupby(["sample_id", "method"], as_index=False)[["spearman", "topk_recall", "artifact_pct", "del_auc", "del_aopc", "ins_auc", "ins_aopc"]].mean()
    summary_stats = {}
    for mk in ("E1", "E2", "E3"):
        sub = img_avg[img_avg["method"] == mk]
        summary_stats[mk] = {}
        for col in ("spearman", "topk_recall", "artifact_pct", "del_auc", "del_aopc", "ins_auc", "ins_aopc"):
            vals = sub[col].dropna().to_numpy()
            ci = bootstrap_ci(vals, n_boot=n_boot, seed=args.seed)
            summary_stats[mk][col] = {
                "mean": float(np.mean(vals)) if len(vals) else float("nan"),
                "std": float(np.std(vals)) if len(vals) else float("nan"),
                "ci_lo": ci["ci_lo"], "ci_hi": ci["ci_hi"], "n": int(len(vals)),
            }

    comparisons = {}
    piv_sp = img_avg.pivot(index="sample_id", columns="method", values="spearman")
    piv_t20 = img_avg.pivot(index="sample_id", columns="method", values="topk_recall")
    for name, a, b in [("E3_vs_E2", "E2", "E3"), ("E1_vs_E2", "E2", "E1")]:
        diff_sp = (piv_sp[b] - piv_sp[a]).dropna().to_numpy()
        diff_t20 = (piv_t20[b] - piv_t20[a]).dropna().to_numpy()
        ci_sp = bootstrap_ci(diff_sp, n_boot=n_boot, seed=args.seed)
        ci_t20 = bootstrap_ci(diff_t20, n_boot=n_boot, seed=args.seed)
        comparisons[name] = {
            "spearman": {"diff_ci": ci_sp, "wilcoxon": paired_wilcoxon(piv_sp[a], piv_sp[b]), "verdict": _verdict_from_ci(ci_sp, True)},
            "topk_recall": {"diff_ci": ci_t20, "wilcoxon": paired_wilcoxon(piv_t20[a], piv_t20[b]), "verdict": _verdict_from_ci(ci_t20, True)},
        }

    report = {
        "is_smoke_test": bool(args.smoke_test),
        "weights_tier": {"model_a": tier_a, "model_b": tier_b},
        "n_images": int(len(test_df)),
        "occ_levels_pct": [int(round(o * 100)) for o in occs],
        "mask_seeds": list(seeds),
        "crop_artifacts": crop_on,
        "lam": args.lam,
        "ocwar_k": k_val,
        "n_boot": n_boot,
        "summary": summary_stats,
        "comparisons": comparisons,
        "conclusion": (
            f"E3 vs E2 Spearman: {comparisons['E3_vs_E2']['spearman']['verdict']} "
            f"(diff={comparisons['E3_vs_E2']['spearman']['diff_ci']['estimate']:+.3f}, "
            f"95% CI [{comparisons['E3_vs_E2']['spearman']['diff_ci']['ci_lo']:+.3f}, "
            f"{comparisons['E3_vs_E2']['spearman']['diff_ci']['ci_hi']:+.3f}], "
            f"p={comparisons['E3_vs_E2']['spearman']['wilcoxon']['p_value']:.4f}). "
            f"E1 vs E2 Spearman: {comparisons['E1_vs_E2']['spearman']['verdict']} "
            f"(diff={comparisons['E1_vs_E2']['spearman']['diff_ci']['estimate']:+.3f}, "
            f"95% CI [{comparisons['E1_vs_E2']['spearman']['diff_ci']['ci_lo']:+.3f}, "
            f"{comparisons['E1_vs_E2']['spearman']['diff_ci']['ci_hi']:+.3f}], "
            f"p={comparisons['E1_vs_E2']['spearman']['wilcoxon']['p_value']:.4f})."
        ),
        "note": "Never claim 'improved' unless the 95% bootstrap CI of the paired difference strictly excludes zero.",
    }
    json_path = out_dir / "benchmark.json"
    save_json(report, json_path)
    print(f"[DONE] Saved {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
