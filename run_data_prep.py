"""CLI runner for Deliverable 2: prepare BUSI manifest, checks, and sanity PNGs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless WSL2/server backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.data_prep import (
    build_or_load_manifest,
    find_candidate_pairs,
    load_merged_mask,
    prepare_busi_files,
    verify_manifest,
)
from src.dataset import build_dataloaders
from src.utils import DATA_RAW_DIR, DEFAULT_SEED, IMAGENET_MEAN, IMAGENET_STD, OUTPUT_DATA_DIR, set_seed


def denorm(x, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    t = x.clone().permute(1, 2, 0).numpy()
    t = t * np.array(std) + np.array(mean)
    return np.clip(t, 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, default=None, help="Optional path to BUSI zip file")
    parser.add_argument("--max-hamming", type=int, default=6, help="pHash Hamming threshold")
    parser.add_argument("--force-rebuild", action="store_true", help="Rebuild manifest from scratch")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    OUTPUT_DATA_DIR.mkdir(parents=True, exist_ok=True)

    busi_root = prepare_busi_files(DATA_RAW_DIR, zip_path=args.zip)
    print(f"Using BUSI_ROOT: {busi_root}")

    manifest_csv = OUTPUT_DATA_DIR / "busi_manifest.csv"
    df, dists = build_or_load_manifest(
        busi_root, manifest_csv, max_hamming=args.max_hamming, seed=args.seed, force_rebuild=args.force_rebuild
    )
    verify_manifest(df)

    print("\n=== Split x Class counts ===")
    print(pd.crosstab(df["split"], df["label_name"], margins=True))
    print("\n=== Multi-mask images ===")
    print(df["num_masks"].value_counts().sort_index().to_string())
    print("\n=== Localization-eligible (non-empty mask) per split ===")
    print(pd.crosstab(df["split"], df["has_nonempty_mask"], margins=True))
    print(f"\nUnique dup groups: {df['dup_group_id'].nunique()} / {len(df)} images")
    print(f"Images in groups of size >= 2: {(df['dup_group_size'] >= 2).sum()}")

    # Sanity plot 1: multi-mask union
    multi_df = df[df["num_masks"] >= 2].head(4)
    if len(multi_df) > 0:
        fig, axes = plt.subplots(len(multi_df), 3, figsize=(9, 3 * len(multi_df)))
        if len(multi_df) == 1:
            axes = axes[None, :]
        for r, (_, row) in enumerate(multi_df.iterrows()):
            im = np.asarray(Image.open(busi_root / row["image_rel_path"]).convert("L"))
            mps = [busi_root / p for p in json.loads(row["mask_rel_paths"])]
            merged = load_merged_mask(mps, expected_hw=im.shape)
            axes[r, 0].imshow(im, cmap="gray"); axes[r, 0].set_title(f"{row['sample_id']} ({row['num_masks']} masks)")
            axes[r, 1].imshow(merged, cmap="gray"); axes[r, 1].set_title(f"Merged (area={row['mask_area_frac']:.3f})")
            axes[r, 2].imshow(im, cmap="gray"); axes[r, 2].imshow(merged, cmap="Reds", alpha=0.4); axes[r, 2].set_title("Overlay")
            for c in range(3):
                axes[r, c].axis("off")
        plt.tight_layout()
        plt.savefig(OUTPUT_DATA_DIR / "sanity_multimask.png", dpi=120)
        plt.close(fig)

    # Sanity plot 2: closest pairs around threshold
    if dists is not None:
        pairs = find_candidate_pairs(df, dists, lo=0, hi=12, max_pairs=16)
        print(f"\n=== Closest image pairs (Hamming <= 12, showing {len(pairs)}) ===")
        if not pairs.empty:
            print(pairs[["sample_a", "sample_b", "label_a", "label_b", "hamming", "exact_match"]].to_string(index=False))
            n_show = min(len(pairs), 8)
            fig, axes = plt.subplots(n_show, 2, figsize=(6, 2.5 * n_show))
            if n_show == 1:
                axes = axes[None, :]
            for r in range(n_show):
                pr = pairs.iloc[r]
                ia = Image.open(busi_root / df.at[pr["idx_a"], "image_rel_path"]).convert("L")
                ib = Image.open(busi_root / df.at[pr["idx_b"], "image_rel_path"]).convert("L")
                axes[r, 0].imshow(ia, cmap="gray"); axes[r, 0].set_title(f"A: {pr['sample_a']}")
                axes[r, 1].imshow(ib, cmap="gray"); axes[r, 1].set_title(f"B: {pr['sample_b']} | d={pr['hamming']} exact={pr['exact_match']}")
                axes[r, 0].axis("off"); axes[r, 1].axis("off")
            plt.tight_layout()
            plt.savefig(OUTPUT_DATA_DIR / "sanity_dup_pairs.png", dpi=120)
            plt.close(fig)

    # Sanity plot 3: DataLoader smoke test + train batch preview
    loaders = build_dataloaders(df, busi_root, batch_size=16, return_eval_masks=True, seed=args.seed)
    tb = next(iter(loaders["train"]))
    vb = next(iter(loaders["val"]))
    print("\nTrain batch shape:", tuple(tb["image"].shape), "| keys:", list(tb.keys()))
    print("Val batch shape:  ", tuple(vb["image"].shape), "| mask shape:", tuple(vb["mask"].shape))

    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for i in range(8):
        ax = axes[i // 4, i % 4]
        ax.imshow(denorm(tb["image"][i]))
        ax.set_title(f"lbl={tb['label'][i].item()} | {tb['sample_id'][i]}")
        ax.axis("off")
    plt.suptitle("Sample augmented TRAIN batch (no vertical flips, no color jitter)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DATA_DIR / "sanity_train_batch.png", dpi=120)
    plt.close(fig)

    print(f"\nSaved sanity PNGs under: {OUTPUT_DATA_DIR}")


if __name__ == "__main__":
    main()
