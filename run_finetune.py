"""Deliverable 3: resumable fine-tuning & val-only LR tuning for Model A and Model B."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from src.data_prep import find_busi_root
from src.data_prep_brain import find_brain_image_root
from src.dataset_registry import get_class_names, get_dataset_spec
from src.dataset import build_dataloaders
from src.models import build_model, build_param_groups_with_llrd, verify_model_attention
from src.utils import (
    DATA_RAW_DIR,
    DEFAULT_SEED,
    OUTPUT_CKPT_DIR,
    OUTPUT_DATA_DIR,
    get_device,
    save_json,
    set_seed,
)


def make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to min_lr_ratio * base_lr."""
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    max_batches: int | None = None,
) -> Tuple[float, float, float]:
    model.train()
    total_loss, n_samples = 0.0, 0
    all_preds, all_labels = [], []

    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        bs = y.size(0)
        total_loss += loss.item() * bs
        n_samples += bs
        all_preds.append(logits.detach().argmax(dim=-1).cpu().numpy())
        all_labels.append(y.detach().cpu().numpy())

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    return total_loss / max(1, n_samples), float(accuracy_score(labels, preds)), float(f1_score(labels, preds, average="macro"))


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    max_batches: int | None = None,
) -> Tuple[float, float, float]:
    model.eval()
    total_loss, n_samples = 0.0, 0
    all_preds, all_labels = [], []

    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)

        bs = y.size(0)
        total_loss += loss.item() * bs
        n_samples += bs
        all_preds.append(logits.argmax(dim=-1).cpu().numpy())
        all_labels.append(y.cpu().numpy())

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    return total_loss / max(1, n_samples), float(accuracy_score(labels, preds)), float(f1_score(labels, preds, average="macro"))


def run_single_training(
    model_kind: str,
    run_dir: Path,
    manifest_df: pd.DataFrame,
    busi_root: Path,
    lr: float,
    layer_decay: float,
    epochs: int,
    warmup_epochs: int,
    batch_size: int,
    weight_decay: float,
    label_smoothing: float,
    drop_rate: float,
    num_workers: int,
    seed: int,
    resume: bool,
    smoke_test: bool,
    num_classes: int = 3,
    dataset_key: str = "busi",
) -> float:
    set_seed(seed)
    device = get_device()
    use_amp = device.type == "cuda"
    run_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(model_kind, num_classes=num_classes, pretrained=True, drop_rate=drop_rate).to(device)
    mean, std = model.get_norm_stats()
    print(f"\n[{model_kind}] device={device} | AMP={use_amp} | norm mean={mean} std={std}")

    if smoke_test:
        verify_model_attention(model, device)

    loaders = build_dataloaders(
        manifest_df=manifest_df,
        busi_root=busi_root,
        batch_size=batch_size,
        mean=mean,
        std=std,
        num_workers=num_workers,
        seed=seed,
        return_eval_masks=False,
    )

    param_groups = build_param_groups_with_llrd(model, base_lr=lr, weight_decay=weight_decay, layer_decay=layer_decay)
    optimizer = torch.optim.AdamW(param_groups)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    steps_per_epoch = 2 if smoke_test else len(loaders["train"])
    total_steps = steps_per_epoch * epochs
    warmup_steps = steps_per_epoch * min(warmup_epochs, max(0, epochs - 1))
    scheduler = make_warmup_cosine_scheduler(optimizer, total_steps=total_steps, warmup_steps=warmup_steps)

    last_ckpt = run_dir / "last.pt"
    best_ckpt = run_dir / "best.pt"
    hist_csv = run_dir / "history.csv"

    start_epoch = 1
    best_val_f1 = -1.0
    history: List[Dict] = []

    if resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_val_f1 = ckpt["best_val_f1"]
        history = ckpt["history"]
        print(f"Resumed {model_kind} from epoch {ckpt['epoch']} (best_val_f1={best_val_f1:.4f})")

    config = {
        "model_kind": model_kind,
        "model_name": model.model_name,
        "norm_mean": list(mean),
        "norm_std": list(std),
        "lr": lr,
        "layer_decay": layer_decay,
        "epochs": epochs,
        "warmup_epochs": warmup_epochs,
        "batch_size": batch_size,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "drop_rate": drop_rate,
        "seed": seed,
        "smoke_test": smoke_test,
        "n_train": int((manifest_df["split"] == "train").sum()),
        "n_val": int((manifest_df["split"] == "val").sum()),
        "dataset": dataset_key,
        "num_classes": num_classes,
        "test_status": "untouched",
    }
    save_json(config, run_dir / "config.json")

    max_b = 2 if smoke_test else None
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, tr_f1 = train_one_epoch(
            model, loaders["train"], criterion, optimizer, scheduler, scaler, device, use_amp, max_batches=max_b
        )
        va_loss, va_acc, va_f1 = evaluate_val(
            model, loaders["val"], criterion, device, use_amp, max_batches=max_b
        )
        dt = time.time() - t0
        cur_lr = optimizer.param_groups[-1]["lr"]
        row = {
            "epoch": epoch,
            "lr_head": cur_lr,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "train_macro_f1": tr_f1,
            "val_loss": va_loss,
            "val_acc": va_acc,
            "val_macro_f1": va_f1,
            "sec": round(dt, 1),
        }
        history.append(row)
        print(
            f"[{model_kind}] Ep {epoch:02d}/{epochs} ({dt:.1f}s) | "
            f"lr={cur_lr:.2e} | tr_loss={tr_loss:.4f} tr_f1={tr_f1:.3f} | "
            f"va_loss={va_loss:.4f} va_acc={va_acc:.3f} va_f1={va_f1:.3f}"
        )

        is_best = va_f1 > best_val_f1
        if is_best:
            best_val_f1 = va_f1
            torch.save(
                {
                    "epoch": epoch,
                    "model_kind": model_kind,
                    "model_name": model.model_name,
                    "model": model.state_dict(),
                    "best_val_f1": best_val_f1,
                    "config": config,
                },
                best_ckpt,
            )

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "best_val_f1": best_val_f1,
                "history": history,
            },
            last_ckpt,
        )
        pd.DataFrame(history).to_csv(hist_csv, index=False)

    print(f"[{model_kind}] Done. Best val macro-F1 = {best_val_f1:.4f} | ckpt -> {best_ckpt}")
    return best_val_f1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["busi", "brain_mri"], default="busi")
    parser.add_argument("--model", choices=["model_a", "model_b", "both"], required=True)
    parser.add_argument("--lr", type=float, default=None, help="Base/head LR (overrides default)")
    parser.add_argument("--layer-decay", type=float, default=None, help="LLRD (default: 1.0 for A, 0.65 for B)")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--drop-rate", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--exclude-conflicts", action="store_true", help="Drop label-conflict duplicate groups")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt if present")
    parser.add_argument("--smoke-test", action="store_true", help="Quick 1-epoch, 2-batch sanity run (CPU/GPU)")
    parser.add_argument("--tune-lr", action="store_true", help="Tune LR on val macro-F1 over preset grid")
    args = parser.parse_args()

    spec = get_dataset_spec(args.dataset)
    manifest_df = pd.read_csv(spec.manifest_csv)
    if args.exclude_conflicts:
        before = len(manifest_df)
        manifest_df = manifest_df[~manifest_df["has_label_conflict"]].reset_index(drop=True)
        print(f"Excluded conflicting-label duplicate groups: {before} -> {len(manifest_df)} images")

    class_names = get_class_names(spec, manifest_df)
    num_classes = len(class_names)
    busi_root = find_busi_root(spec.raw_dir) if args.dataset == "busi" else find_brain_image_root(spec.raw_dir)
    assert busi_root is not None, f"Could not find {spec.display_name} images under {spec.raw_dir}"
    ckpt_root = spec.ckpt_dir
    ckpt_root.mkdir(parents=True, exist_ok=True)
    print(f"Dataset={args.dataset} ({spec.display_name}) | classes={class_names} | root={busi_root}")

    kinds = ["model_a", "model_b"] if args.model == "both" else [args.model]
    default_lrs = {"model_a": 3e-5, "model_b": 3e-4}
    default_ld = {"model_a": 1.0, "model_b": 0.65}
    lr_grids = {"model_a": [1e-5, 3e-5, 1e-4], "model_b": [1e-4, 3e-4, 5e-4]}

    for kind in kinds:
        ld = args.layer_decay if args.layer_decay is not None else default_ld[kind]
        if args.smoke_test:
            out_dir = ckpt_root / f"{kind}_smoke"
            run_single_training(
                kind, out_dir, manifest_df, busi_root,
                lr=args.lr or default_lrs[kind], layer_decay=ld,
                epochs=1, warmup_epochs=0, batch_size=min(args.batch_size, 4),
                weight_decay=args.weight_decay, label_smoothing=args.label_smoothing,
                drop_rate=args.drop_rate, num_workers=0, seed=args.seed,
                resume=False, smoke_test=True, num_classes=num_classes, dataset_key=args.dataset,
            )
        elif args.tune_lr:
            rows = []
            for cand_lr in lr_grids[kind]:
                tag = f"{cand_lr:.0e}".replace("-0", "-")
                out_dir = ckpt_root / f"{kind}_tune_{tag}"
                best_f1 = run_single_training(
                    kind, out_dir, manifest_df, busi_root,
                    lr=cand_lr, layer_decay=ld,
                    epochs=args.epochs, warmup_epochs=args.warmup_epochs,
                    batch_size=args.batch_size, weight_decay=args.weight_decay,
                    label_smoothing=args.label_smoothing, drop_rate=args.drop_rate,
                    num_workers=args.num_workers, seed=args.seed,
                    resume=args.resume, smoke_test=False, num_classes=num_classes, dataset_key=args.dataset,
                )
                rows.append({"model_kind": kind, "lr": cand_lr, "layer_decay": ld, "best_val_f1": best_f1, "run_dir": str(out_dir)})
            res_df = pd.DataFrame(rows).sort_values("best_val_f1", ascending=False)
            res_df.to_csv(ckpt_root / f"{kind}_lr_tuning.csv", index=False)
            print(f"\n=== [{kind}] Val LR Tuning Summary ===\n{res_df.to_string(index=False)}")
        else:
            out_dir = ckpt_root / kind
            run_single_training(
                kind, out_dir, manifest_df, busi_root,
                lr=args.lr or default_lrs[kind], layer_decay=ld,
                epochs=args.epochs, warmup_epochs=args.warmup_epochs,
                batch_size=args.batch_size, weight_decay=args.weight_decay,
                label_smoothing=args.label_smoothing, drop_rate=args.drop_rate,
                num_workers=args.num_workers, seed=args.seed,
                resume=args.resume, smoke_test=False, num_classes=num_classes, dataset_key=args.dataset,
            )


if __name__ == "__main__":
    main()
