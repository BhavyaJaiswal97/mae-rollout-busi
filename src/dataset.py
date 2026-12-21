"""PyTorch Dataset, ultrasound-safe transforms, and deterministic DataLoaders."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data_prep import load_merged_mask
from src.utils import DEFAULT_SEED, IMAGENET_MEAN, IMAGENET_STD


def build_transforms(
    img_size: int = 224,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
    is_train: bool = False,
) -> transforms.Compose:
    """Anatomy-safe ultrasound transforms (no vertical flips or hue/saturation jitter)."""
    ops = [transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC)]
    if is_train:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.92, 1.08)),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.0, hue=0.0),
            ]
        )
    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    return transforms.Compose(ops)


class BUSIDataset(Dataset):
    """Breast Ultrasound Images dataset backed by a split manifest CSV."""

    def __init__(
        self,
        df: pd.DataFrame,
        busi_root: Path,
        transform: Optional[Callable] = None,
        return_mask: bool = False,
        img_size: int = 224,
        split_name: str = "unspecified",
    ) -> None:
        if return_mask and split_name == "train":
            raise ValueError("Lesion masks are for evaluation only, never training.")
        self.df = df.reset_index(drop=True)
        self.busi_root = Path(busi_root)
        self.transform = transform
        self.return_mask = return_mask
        self.img_size = img_size
        self.split_name = split_name

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        img_path = self.busi_root / row["image_rel_path"]

        with Image.open(img_path) as im:
            gray = im.convert("L")
            orig_hw = (gray.height, gray.width)
            rgb = Image.merge("RGB", (gray, gray, gray))

        x = self.transform(rgb) if self.transform is not None else transforms.ToTensor()(rgb)

        item = {
            "image": x,
            "label": int(row["label"]),
            "sample_id": row["sample_id"],
            "has_nonempty_mask": bool(row["has_nonempty_mask"]),
            "index": idx,
        }

        if self.return_mask:
            rel_masks = json.loads(row["mask_rel_paths"])
            if rel_masks:
                mask_hw = load_merged_mask([self.busi_root / p for p in rel_masks], expected_hw=orig_hw)
            else:
                mask_hw = np.zeros(orig_hw, dtype=np.uint8)
            mask_resized = cv2.resize(
                mask_hw, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST
            )
            item["mask"] = torch.from_numpy(mask_resized.astype(np.uint8))

        return item


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)


def build_dataloaders(
    manifest_df: pd.DataFrame,
    busi_root: Path,
    img_size: int = 224,
    batch_size: int = 16,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
    num_workers: int = 2,
    seed: int = DEFAULT_SEED,
    return_eval_masks: bool = False,
) -> Dict[str, DataLoader]:
    """Create train/val/test DataLoaders from a split manifest DataFrame."""
    g = torch.Generator().manual_seed(seed)
    loaders: Dict[str, DataLoader] = {}

    for sp in ["train", "val", "test"]:
        sub = manifest_df[manifest_df["split"] == sp].reset_index(drop=True)
        is_train = sp == "train"
        ds = BUSIDataset(
            df=sub,
            busi_root=busi_root,
            transform=build_transforms(img_size=img_size, mean=mean, std=std, is_train=is_train),
            return_mask=(return_eval_masks and not is_train),
            img_size=img_size,
            split_name=sp,
        )
        loaders[sp] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=_seed_worker,
            generator=g if is_train else None,
            drop_last=False,
        )
    return loaders
