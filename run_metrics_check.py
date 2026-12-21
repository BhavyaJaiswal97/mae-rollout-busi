"""Deliverable 6 check: unit tests + 1-image deletion/insertion smoke test (mean vs blur vs random)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.data_prep import find_busi_root
from src.dataset import BUSIDataset, build_transforms
from src.metrics import deletion_insertion_curves, verify_metrics_unit
from src.models import build_model
from src.rollout import attention_rollout
from src.utils import DATA_RAW_DIR, OUTPUT_DATA_DIR, get_device, set_seed


def main() -> None:
    verify_metrics_unit()
    set_seed(42)
    device = get_device()

    df = pd.read_csv(OUTPUT_DATA_DIR / "busi_manifest.csv")
    busi_root = find_busi_root(DATA_RAW_DIR)
    row_df = df[(df["split"] == "val") & (df["has_nonempty_mask"])].head(1).reset_index(drop=True)

    model = build_model("model_b", num_classes=3, pretrained=True).to(device)
    mean, std = model.get_norm_stats()
    ds = BUSIDataset(row_df, busi_root, transform=build_transforms(224, mean, std, False), split_name="val")
    x = ds[0]["image"].to(device)

    with torch.no_grad():
        logits, rmap = attention_rollout(model, x.unsqueeze(0), normalize=True)
    tc = int(logits.argmax(dim=-1).item())
    imp = rmap[0].cpu().numpy()
    rand_order = np.random.default_rng(42).permutation(196)

    for strat in ["mean", "blur"]:
        res = deletion_insertion_curves(model, x, imp, tc, fill_strategy=strat, n_steps=7, chunk_size=8)
        rnd = deletion_insertion_curves(model, x, imp, tc, fill_strategy=strat, n_steps=7, chunk_size=8, patch_order=rand_order)
        print(
            f"[{strat:4s}] E2  del_AUC={res['deletion_auc']:.3f} ins_AUC={res['insertion_auc']:.3f} | "
            f"RAND del_AUC={rnd['deletion_auc']:.3f} ins_AUC={rnd['insertion_auc']:.3f}"
        )


if __name__ == "__main__":
    main()
