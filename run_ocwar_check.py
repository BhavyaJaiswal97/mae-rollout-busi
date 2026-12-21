"""Deliverable 5 check: run OC-WAR unit tests + live E3 ablation visual check on val images."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_prep import find_busi_root
from src.dataset import BUSIDataset, build_transforms
from src.models import build_model
from src.ocwar import apply_variance_penalty, ocwar_explain, verify_ocwar_unit
from src.rollout import upsample_map
from src.utils import DATA_RAW_DIR, OUTPUT_DATA_DIR, OUTPUT_RES_DIR, get_device, set_seed


def main() -> None:
    verify_ocwar_unit()
    set_seed(42)
    device = get_device()
    fig_dir = OUTPUT_RES_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(OUTPUT_DATA_DIR / "busi_manifest.csv")
    busi_root = find_busi_root(DATA_RAW_DIR)
    sample_df = df[(df["split"] == "val") & (df["has_nonempty_mask"])].head(3).reset_index(drop=True)

    model = build_model("model_b", num_classes=3, pretrained=True).to(device)
    mean, std = model.get_norm_stats()
    ds = BUSIDataset(sample_df, busi_root, transform=build_transforms(224, mean, std, False),
                     return_mask=True, split_name="val")

    fig, axes = plt.subplots(len(sample_df), 6, figsize=(17, 3 * len(sample_df)))
    for r in range(len(sample_df)):
        row = sample_df.iloc[r]
        ds_raw = BUSIDataset(sample_df.iloc[[r]], busi_root, transform=build_transforms(224, (0, 0, 0), (1, 1, 1), False),
                             return_mask=True, split_name="val")[0]
        img = ds_raw["image"][0].numpy()
        mask = ds_raw["mask"].numpy()
        x = ds[r]["image"].to(device)

        res = ocwar_explain(model, x, k=5, mask_ratio_range=(0.10, 0.30), lam=0.5, seed=42 + r)
        v = res["var_map"]
        print(
            f"[{row['sample_id']}] unseen_patches={res['n_unseen_patches']} | "
            f"var_pct(50/90/max)={np.percentile(v,50):.4f}/{np.percentile(v,90):.4f}/{v.max():.4f} | "
            f"min exp(-lam*V): l=0.1->{np.exp(-0.1*v.max()):.3f}, "
            f"l=0.5->{np.exp(-0.5*v.max()):.3f}, l=1.0->{np.exp(-1.0*v.max()):.3f}"
        )

        e2 = upsample_map(res["orig_map"], 224)
        mean_only = upsample_map(res["mean_only_map"], 224)
        v_up = upsample_map(v, 224)
        oc_1 = upsample_map(apply_variance_penalty(res["r_bar_raw"], v, lam=1.0, normalize=True), 224)

        panels = [
            (img, None, row["sample_id"], "gray"),
            (img, mask, "GT Mask (eval only)", "Reds"),
            (img, e2, "E2: Orig Rollout", "jet"),
            (img, mean_only, "Ablation: Mean (λ=0)", "jet"),
            (v_up, None, "Patch Variance V_i", "magma"),
            (img, oc_1, "E3: OC-WAR (λ=1.0)", "jet"),
        ]
        for c, (base, ov, title, cmap) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(base, cmap="gray" if ov is not None else cmap)
            if ov is not None:
                ax.imshow(ov, cmap=cmap, alpha=0.45)
            ax.set_title(title, fontsize=9)
            ax.axis("off")

    plt.suptitle("Deliverable 5 Sanity Check: E2 vs OC-WAR Ablations (Pretrained weights — NOT fine-tuned yet!)", y=1.01)
    plt.tight_layout()
    out_path = fig_dir / "sanity_ocwar_e3.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved OC-WAR grid -> {out_path}")


if __name__ == "__main__":
    main()
