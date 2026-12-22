"""Problem 1: Identical BUSI fine-tuning script for Model A (supervised) and Model B (MAE).

Settings match project protocol:
- Stratified 70/15/15 split from outputs/data/busi_manifest.csv (fixed seed=42)
- Explicit pHash train-vs-test zero-leakage check printed and saved
- Automatic border / bright scale-bar cropping applied identically to train/val/test
- Augmentations: horizontal flip, small rotation (+/-10 deg), brightness/contrast (NO lesion-cutting crops)
- AdamW, lr=1e-4 backbone / 1e-3 head, layer-wise LR decay 0.75, label smoothing 0.1,
  class-weighted CrossEntropyLoss, 30 epochs, early stopping on validation macro-F1, AMP if CUDA exists
- Saves checkpoints/sup_vit_busi.pth, checkpoints/mae_vit_busi.pth, and metrics JSONs incl. ECE.
"""
from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.artifact_detector import auto_crop_borders_and_bars
from src.data_prep import find_busi_root
from src.models import build_model
from src.reporting import compute_ece
from src.utils import (
    CLASS_NAMES,
    DATA_RAW_DIR,
    DEFAULT_SEED,
    OUTPUT_DATA_DIR,
    PROJECT_ROOT,
    get_device,
    save_json,
    set_seed,
)


def check_train_test_phash_leakage(df: pd.DataFrame, max_hamming: int = 6) -> Dict:
    """Verify no test image matches or near-matches any train image by 64-bit pHash."""
    tr = df[df["split"] == "train"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)

    def _to_bits(series: pd.Series) -> np.ndarray:
        rows = []
        for hx in series:
            val = int(str(hx), 16)
            rows.append([(val >> b) & 1 for b in range(63, -1, -1)])
        return np.asarray(rows, dtype=np.float32)

    bt = _to_bits(tr["phash"])
    be = _to_bits(te["phash"])
    dists = be.sum(1)[:, None] + bt.sum(1)[None, :] - 2.0 * (be @ bt.T)
    dists = np.maximum(np.rint(dists).astype(np.int32), 0)
    min_per_test = dists.min(axis=1)
    exact_sha_overlap = len(set(tr["sha256"]) & set(te["sha256"]))
    report = {
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "exact_sha256_overlap": int(exact_sha_overlap),
        "phash_min_hamming": int(min_per_test.min()),
        "phash_le_threshold_count": int((min_per_test <= max_hamming).sum()),
        "threshold": int(max_hamming),
        "passed": bool(exact_sha_overlap == 0 and int((min_per_test <= max_hamming).sum()) == 0),
    }
    print(f"[LEAKAGE CHECK] {report}")
    return report


def build_busi_transforms(mean: Tuple[float, ...], std: Tuple[float, ...], is_train: bool) -> transforms.Compose:
    """Ultrasound-safe transforms: NO crops that could cut the lesion, NO vertical flips."""
    ops = []
    if is_train:
        ops.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.0, hue=0.0),
        ])
    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    return transforms.Compose(ops)


class CroppedBUSIDataset(Dataset):
    """BUSI dataset applying identical automatic border/scale-bar cropping before transforms."""

    def __init__(self, df: pd.DataFrame, busi_root: Path, transform, crop_artifacts: bool = True) -> None:
        self.df = df.reset_index(drop=True)
        self.busi_root = Path(busi_root)
        self.transform = transform
        self.crop_artifacts = crop_artifacts

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        with Image.open(self.busi_root / row["image_rel_path"]) as im:
            gray = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
        if self.crop_artifacts:
            gray, _, _ = auto_crop_borders_and_bars(gray, mask=None, out_size=224)
            pil_l = Image.fromarray(np.clip(gray * 255.0, 0, 255).round().astype(np.uint8))
        else:
            pil_l = Image.fromarray(np.clip(gray * 255.0, 0, 255).round().astype(np.uint8)).resize((224, 224), Image.BICUBIC)
        rgb = Image.merge("RGB", (pil_l, pil_l, pil_l))
        return self.transform(rgb), int(row["label"])


def _layer_id(name: str, model_kind: str, num_layers: int) -> int:
    import re
    if model_kind == "model_a":
        if any(k in name for k in ("cls_token", "pos_embed", "patch_embed", "pos_drop", "patch_drop")):
            return 0
        m = re.search(r"blocks\.(\d+)\.", name)
        return int(m.group(1)) + 1 if m else num_layers + 1
    if "embeddings." in name:
        return 0
    m = re.search(r"(?:encoder\.layers?|layers)\.(\d+)\.", name)
    return int(m.group(1)) + 1 if m else num_layers + 1


def build_backbone_head_llrd_groups(
    model: nn.Module,
    backbone_lr: float = 1e-4,
    head_lr: float = 1e-3,
    layer_decay: float = 0.75,
    weight_decay: float = 0.05,
) -> List[Dict]:
    """AdamW groups: head at head_lr, backbone top layer at backbone_lr decaying by layer_decay."""
    n_layers = model.num_layers
    groups: Dict[Tuple[int, bool], Dict] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = (name.startswith("head") or name.startswith("backbone.head"))
        no_decay = (
            param.ndim <= 1
            or name.endswith(".bias")
            or any(k in name for k in ("cls_token", "pos_embed", "position_embeddings", "norm", "layernorm"))
        )
        lid = n_layers + 1 if is_head else _layer_id(name, model.model_kind, n_layers)
        lr = head_lr if is_head else backbone_lr * (layer_decay ** max(0, n_layers - lid))
        key = (lid, no_decay)
        if key not in groups:
            groups[key] = {"params": [], "lr": lr, "weight_decay": 0.0 if no_decay else weight_decay}
        groups[key]["params"].append(param)
    return list(groups.values())


@torch.no_grad()
def evaluate_split(model: nn.Module, loader: DataLoader, device: torch.device, max_batches: int | None = None) -> Dict:
    model.eval()
    probs_all, labels_all = [], []
    for b_idx, (x, y) in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        lg = model(x)
        probs_all.append(torch.softmax(lg, dim=-1).cpu().numpy())
        labels_all.append(y.numpy())
    y_true = np.concatenate(labels_all)
    y_prob = np.concatenate(probs_all)
    y_pred = y_prob.argmax(axis=1)
    rec = recall_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_recall": {CLASS_NAMES[i]: float(rec[i]) for i in range(len(CLASS_NAMES))},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "ece": float(compute_ece(y_true, y_prob, n_bins=15)["ece"]),
    }



def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def acquire_train_lock(lock_path: Path) -> None:
    """Create atomic lockfile so only one train_busi.py runs at a time."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.exists():
        try:
            old_pid = int(lock_path.read_text(encoding="utf-8").strip().splitlines()[0])
        except Exception:
            old_pid = -1
        if old_pid > 0 and _pid_alive(old_pid):
            raise SystemExit(
                f"[REFUSED] Another train_busi.py is already running (PID {old_pid}). "
                f"Lock file: {lock_path}. Wait for it to finish or remove stale lock."
            )
        print(f"[WARN] Removing stale lock file from dead PID {old_pid}: {lock_path}")
        lock_path.unlink(missing_ok=True)

    fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(f"{os.getpid()}\n{time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    def _cleanup() -> None:
        try:
            if lock_path.exists():
                first_line = lock_path.read_text(encoding="utf-8").strip().splitlines()[0]
                if int(first_line) == os.getpid():
                    lock_path.unlink(missing_ok=True)
        except Exception:
            pass

    atexit.register(_cleanup)


def freeze_first_n_blocks(model: nn.Module, n_freeze: int) -> Dict[str, int]:
    """Freeze patch embeddings and the first n_freeze transformer blocks (0 = full fine-tune)."""
    if n_freeze <= 0:
        total = sum(p.numel() for p in model.parameters())
        return {"frozen_params": 0, "trainable_params": total, "freeze_blocks": 0}

    for name, param in model.named_parameters():
        lid = _layer_id(name, model.model_kind, model.num_layers)
        # lid=0 is embeddings/pos_embed; lid=1..n_freeze are first n_freeze transformer blocks
        if lid <= n_freeze:
            param.requires_grad = False
        else:
            param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return {"frozen_params": frozen, "trainable_params": trainable, "freeze_blocks": int(n_freeze)}


def train_one_model(
    model_kind: str,
    ckpt_out: Path,
    metrics_out: Path,
    df: pd.DataFrame,
    busi_root: Path,
    leakage_report: Dict,
    epochs: int = 30,
    batch_size: int = 16,
    backbone_lr: float = 1e-4,
    head_lr: float = 1e-3,
    layer_decay: float = 0.75,
    label_smoothing: float = 0.1,
    patience: int = 7,
    crop_artifacts: bool = True,
    freeze_blocks: int = 0,
    num_workers: int = 0,
    max_minutes: float | None = None,
    seed: int = DEFAULT_SEED,
    smoke_test: bool = False,
) -> None:
    set_seed(seed, deterministic=True)
    device = get_device()
    use_amp = device.type == "cuda"
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)

    model = build_model(model_kind, num_classes=3, pretrained=not smoke_test, drop_rate=0.1).to(device)
    freeze_info = freeze_first_n_blocks(model, freeze_blocks)
    mean, std = model.get_norm_stats()
    print(f"[{model_kind}] freeze_blocks={freeze_info['freeze_blocks']} | trainable={freeze_info['trainable_params']/1e6:.2f}M | frozen={freeze_info['frozen_params']/1e6:.2f}M")

    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    va_df = df[df["split"] == "val"].reset_index(drop=True)
    te_df = df[df["split"] == "test"].reset_index(drop=True)

    # Inverse-frequency class weights from TRAIN split only
    counts = np.bincount(tr_df["label"].to_numpy(dtype=int), minlength=3).astype(np.float32)
    cls_w = counts.sum() / (len(counts) * np.maximum(counts, 1.0))
    cls_w_t = torch.tensor(cls_w, device=device, dtype=torch.float32)
    print(f"\n[{model_kind}] device={device} | AMP={use_amp} | crop={crop_artifacts} | class_weights={cls_w.round(3).tolist()}")

    def _mk_loader(sub_df, is_train):
        ds = CroppedBUSIDataset(sub_df, busi_root, build_busi_transforms(mean, std, is_train), crop_artifacts=crop_artifacts)
        gen = torch.Generator().manual_seed(seed)
        return DataLoader(ds, batch_size=min(batch_size, 4) if smoke_test else batch_size,
                          shuffle=is_train, num_workers=0 if smoke_test else num_workers,
                          pin_memory=use_amp, generator=gen if is_train else None)

    tr_loader = _mk_loader(tr_df, True)
    va_loader = _mk_loader(va_df, False)
    te_loader = _mk_loader(te_df, False)

    param_groups = build_backbone_head_llrd_groups(model, backbone_lr=backbone_lr, head_lr=head_lr, layer_decay=layer_decay)
    optimizer = torch.optim.AdamW(param_groups)
    criterion = nn.CrossEntropyLoss(weight=cls_w_t, label_smoothing=label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    steps_per_ep = 2 if smoke_test else len(tr_loader)
    total_steps = max(1, steps_per_ep * epochs)
    warmup_steps = int(0.1 * total_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        return 0.01 + 0.495 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best_val_f1 = -1.0
    best_epoch = 0
    bad_epochs = 0
    history = []

    train_start = time.time()
    ep_times: List[float] = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0; n_tr = 0
        for b_idx, (x, y) in enumerate(tr_loader):
            if smoke_test and b_idx >= 2:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                lg = model(x)
                loss = criterion(lg, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update(); scheduler.step()
            tr_loss += loss.item() * y.size(0); n_tr += y.size(0)

        va_m = evaluate_split(model, va_loader, device, max_batches=2 if smoke_test else None)
        dt = time.time() - t0
        ep_times.append(dt)
        avg_ep = sum(ep_times) / len(ep_times)
        eta_min = (avg_ep * (epochs - epoch)) / 60.0
        history.append({"epoch": epoch, "train_loss": tr_loss / max(1, n_tr), "val_macro_f1": va_m["macro_f1"], "val_acc": va_m["accuracy"], "val_ece": va_m["ece"], "sec": round(dt, 1)})
        print(f"[{model_kind}] Ep {epoch:02d}/{epochs} ({dt:.1f}s, ETA {eta_min:.1f}m) | tr_loss={tr_loss/max(1,n_tr):.4f} | va_acc={va_m['accuracy']:.3f} va_f1={va_m['macro_f1']:.3f} va_ece={va_m['ece']:.3f}", flush=True)

        if va_m["macro_f1"] > best_val_f1:
            best_val_f1 = va_m["macro_f1"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save({
                "epoch": epoch,
                "model_kind": model_kind,
                "model_name": model.model_name,
                "model": model.state_dict(),
                "best_val_f1": best_val_f1,
                "norm_mean": list(mean),
                "norm_std": list(std),
                "crop_artifacts": crop_artifacts,
                "seed": seed,
            }, ckpt_out)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[{model_kind}] Early stopping at epoch {epoch} (best val macro-F1={best_val_f1:.4f} @ ep {best_epoch}).", flush=True)
                break
        if max_minutes is not None and (time.time() - train_start) / 60.0 >= max_minutes:
            print(f"[{model_kind}] Reached --max-minutes={max_minutes}; stopping gracefully and keeping best ckpt.", flush=True)
            break

    # Final held-out test metrics from BEST validation checkpoint
    ck = torch.load(ckpt_out, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    test_m = evaluate_split(model, te_loader, device, max_batches=2 if smoke_test else None)
    val_m = evaluate_split(model, va_loader, device, max_batches=2 if smoke_test else None)

    summary = {
        "model_kind": model_kind,
        "model_name": model.model_name,
        "checkpoint": str(ckpt_out),
        "best_epoch": int(best_epoch),
        "epochs_run": int(len(history)),
        "settings": {
            "backbone_lr": backbone_lr, "head_lr": head_lr, "layer_decay": layer_decay,
            "label_smoothing": label_smoothing, "class_weights": cls_w.tolist(),
            "batch_size": batch_size, "crop_artifacts": crop_artifacts, "freeze_blocks": freeze_blocks, "num_workers": num_workers, "max_minutes": max_minutes, "seed": seed,
            "smoke_test": smoke_test,
        },
        "leakage_check": leakage_report,
        "val_metrics": val_m,
        "test_metrics": test_m,
        "history": history,
    }
    save_json(summary, metrics_out)
    print(f"[{model_kind}] Saved {ckpt_out} | TEST acc={test_m['accuracy']:.3f} macro_f1={test_m['macro_f1']:.3f} ece={test_m['ece']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["sup", "mae", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--layer-decay", type=float, default=0.75)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--no-crop", action="store_true", help="Disable auto border/scale-bar crop")
    parser.add_argument("--freeze-blocks", type=int, default=None, help="Freeze first N blocks (default: 8 on CPU, 0 on CUDA)")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (default: 0 on CPU, 2 on CUDA)")
    parser.add_argument("--max-minutes", type=float, default=None, help="Gracefully stop each model after N minutes")
    parser.add_argument("--hold-lock-sec", type=float, default=0.0, help="Internal lock test hook")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--smoke-test", action="store_true", help="1-epoch, 2-batch verification (writes to checkpoints/_smoke/)")
    args = parser.parse_args()

    n_threads = os.cpu_count() or 1
    torch.set_num_threads(n_threads)
    dev_is_cuda = torch.cuda.is_available()
    eff_freeze = (0 if dev_is_cuda else 8) if args.freeze_blocks is None else args.freeze_blocks
    eff_workers = (2 if dev_is_cuda else 0) if args.num_workers is None else args.num_workers
    lock_path = PROJECT_ROOT / "checkpoints" / ".train.lock"
    acquire_train_lock(lock_path)
    if args.hold_lock_sec > 0:
        print(f"Holding lock {lock_path} for {args.hold_lock_sec}s (PID {os.getpid()})", flush=True)
        time.sleep(args.hold_lock_sec)

    df = pd.read_csv(OUTPUT_DATA_DIR / "busi_manifest.csv")
    busi_root = find_busi_root(DATA_RAW_DIR)
    assert busi_root is not None, f"BUSI images missing under {DATA_RAW_DIR}"
    leakage = check_train_test_phash_leakage(df, max_hamming=6)
    assert leakage["exact_sha256_overlap"] == 0, "Exact train/test leakage detected!"

    ckpt_dir = PROJECT_ROOT / "checkpoints" / ("_smoke" if args.smoke_test else "")
    targets = []
    if args.model in ("sup", "both"):
        targets.append(("model_a", ckpt_dir / "sup_vit_busi.pth", ckpt_dir / "sup_vit_busi_metrics.json"))
    if args.model in ("mae", "both"):
        targets.append(("model_b", ckpt_dir / "mae_vit_busi.pth", ckpt_dir / "mae_vit_busi_metrics.json"))

    for kind, cp, mp in targets:
        train_one_model(
            model_kind=kind, ckpt_out=cp, metrics_out=mp,
            df=df, busi_root=busi_root, leakage_report=leakage,
            epochs=1 if args.smoke_test else args.epochs,
            batch_size=args.batch_size,
            backbone_lr=args.backbone_lr, head_lr=args.head_lr,
            layer_decay=args.layer_decay, label_smoothing=args.label_smoothing,
            patience=args.patience, crop_artifacts=not args.no_crop,
            freeze_blocks=eff_freeze, num_workers=eff_workers, max_minutes=args.max_minutes,
            seed=args.seed, smoke_test=args.smoke_test,
        )


if __name__ == "__main__":
    main()
