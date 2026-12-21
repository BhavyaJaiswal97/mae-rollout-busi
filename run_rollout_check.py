"""Deliverable 4 check: verify E1 (Model A) & E2 (Model B) rollout and save overlay PNG."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data_prep import find_busi_root
from src.dataset import BUSIDataset, build_transforms
from src.models import build_model
from src.rollout import attention_rollout, upsample_map, verify_rollout
from src.utils import DATA_RAW_DIR, OUTPUT_DATA_DIR, OUTPUT_RES_DIR, get_device, set_seed


def main() -> None:
    set_seed(42)
    device = get_device()
    fig_dir = OUTPUT_RES_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(OUTPUT_DATA_DIR / "busi_manifest.csv")
    busi_root = find_busi_root(DATA_RAW_DIR)
    # Show 4 val lesion images (never peek at test for qualitative dev checks)
    sample_df = df[(df["split"] == "val") & (df["has_nonempty_mask"])].head(4).reset_index(drop=True)

    results = {}
    for kind in ["model_a", "model_b"]:
        model = build_model(kind, num_classes=3, pretrained=True).to(device)
        verify_rollout(model, device)
        mean, std = model.get_norm_stats()
        ds = BUSIDataset(sample_df, busi_root, transform=build_transforms(224, mean, std, False),
                         return_mask=True, split_name="val")
        xs = torch.stack([ds[i]["image"] for i in range(len(ds))]).to(device)
        with torch.no_grad():
            logits, maps = attention_rollout(model, xs, normalize=True)
        results[kind] = maps.cpu().numpy()
        print(f"[{kind}] Computed {len(ds)} rollout maps (NOTE: pretrained/unfine-tuned weights for sanity check only).")

    fig, axes = plt.subplots(len(sample_df), 4, figsize=(12, 3 * len(sample_df)))
    for r in range(len(sample_df)):
        row = sample_df.iloc[r]
        ds_raw = BUSIDataset(sample_df.iloc[[r]], busi_root, transform=build_transforms(224, (0, 0, 0), (1, 1, 1), False),
                             return_mask=True, split_name="val")[0]
        img = ds_raw["image"][0].numpy()  # grayscale in [0, 1]
        mask = ds_raw["mask"].numpy()

        axes[r, 0].imshow(img, cmap="gray")
        axes[r, 0].set_title(f"{row['sample_id']}")
        axes[r, 1].imshow(img, cmap="gray")
        axes[r, 1].imshow(mask, cmap="Reds", alpha=0.45)
        axes[r, 1].set_title("GT Lesion Mask (eval only)")
        for col, (kind, title) in enumerate([("model_a", "E1: Model A Rollout"), ("model_b", "E2: Model B Rollout")], start=2):
            hm = upsample_map(results[kind][r], 224)
            axes[r, col].imshow(img, cmap="gray")
            axes[r, col].imshow(hm, cmap="jet", alpha=0.45)
            axes[r, col].set_title(title)
        for c in range(4):
            axes[r, c].axis("off")

    plt.suptitle("Deliverable 4 Sanity Check (Pretrained weights — NOT fine-tuned yet!)", y=1.01)
    plt.tight_layout()
    out_path = fig_dir / "sanity_rollout_e1_e2.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved overlay grid -> {out_path}")


if __name__ == "__main__":
    main()
