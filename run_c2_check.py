"""Deliverable 6b (C2) check: verify exact mask alignment, norm roundtrip, & save visual comparison."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data_prep import find_busi_root
from src.dataset import BUSIDataset, build_transforms
from src.mae_inpainter import MAEInpainter
from src.metrics import deletion_insertion_curves, make_fill_baseline
from src.models import build_model
from src.rollout import attention_rollout
from src.utils import DATA_RAW_DIR, OUTPUT_DATA_DIR, OUTPUT_RES_DIR, get_device, set_seed


def main() -> None:
    set_seed(42)
    device = get_device()
    fig_dir = OUTPUT_RES_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(OUTPUT_DATA_DIR / "busi_manifest.csv")
    busi_root = find_busi_root(DATA_RAW_DIR)
    row_df = df[(df["split"] == "val") & (df["has_nonempty_mask"])].head(1).reset_index(drop=True)

    inpainter = MAEInpainter("facebook/vit-mae-base", device=device)

    # Test with Model A stats (0.5/0.5) to prove cross-normalization + exact mask matching works!
    model_a = build_model("model_a", num_classes=3, pretrained=True).to(device)
    mean_a, std_a = model_a.get_norm_stats()
    ds_a = BUSIDataset(row_df, busi_root, transform=build_transforms(224, mean_a, std_a, False), split_name="val")
    x_a = ds_a[0]["image"].to(device)

    # Deterministic 50% mask -> verify exact patch alignment inside ViTMAEForPreTraining
    rng = np.random.default_rng(0)
    keep = np.ones(196, dtype=bool)
    keep[rng.choice(196, size=98, replace=False)] = False
    keep_14 = keep.reshape(14, 14)

    x_mae_imp = inpainter.inpaint_single(x_a, keep_14, src_mean=mean_a, src_std=std_a, verify_mask=True)
    # Check kept pixels were preserved exactly
    keep_px = torch.from_numpy(keep_14).repeat_interleave(16, 0).repeat_interleave(16, 1).unsqueeze(0).expand(3, -1, -1).to(device)
    max_kept_err = (x_mae_imp[keep_px] - x_a[keep_px]).abs().max().item()
    assert max_kept_err < 1e-5, f"Kept pixels drifted! max_err={max_kept_err}"
    print(f"[OK] MAEInpainter exact mask match verified (98/196 kept, max_kept_err={max_kept_err:.2e}).")

    # Visual comparison: Original | Mean fill | Blur fill | MAE Inpaint (50% removed)
    def to_img(t):
        return ((t.cpu() * torch.tensor(std_a).view(3, 1, 1) + torch.tensor(mean_a).view(3, 1, 1)).clamp(0, 1).permute(1, 2, 0).numpy())

    x_mean = torch.where(keep_px, x_a, make_fill_baseline(x_a, "mean"))
    x_blur = torch.where(keep_px, x_a, make_fill_baseline(x_a, "blur"))
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, (t, title) in zip(axes, [(x_a, "Original"), (x_mean, "Mean fill (50% del)"),
                                      (x_blur, "Blur fill (50% del)"), (x_mae_imp, "MAE Inpaint (50% del)")]):
        ax.imshow(to_img(t)); ax.set_title(title, fontsize=10); ax.axis("off")
    plt.tight_layout()
    out_png = fig_dir / "sanity_c2_fills.png"
    plt.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved fill comparison -> {out_png}")

    # Quick 1-image deletion/insertion curve check across all 3 fills (5 steps for fast CPU check)
    with torch.no_grad():
        lg, rm = attention_rollout(model_a, x_a.unsqueeze(0), normalize=True)
    tc = int(lg.argmax(-1).item())
    imp = rm[0].cpu().numpy()
    for label, strat, fn in [
        ("mean", "mean", None),
        ("blur", "blur", None),
        ("mae",  "mean", inpainter.make_render_fn(mean_a, std_a)),
    ]:
        res = deletion_insertion_curves(model_a, x_a, imp, tc, fill_strategy=strat, n_steps=4, custom_render_fn=fn, chunk_size=5)
        print(f"[{label:4s}] E1 del_AUC={res['deletion_auc']:.3f} ins_AUC={res['insertion_auc']:.3f}")


if __name__ == "__main__":
    main()
