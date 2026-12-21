"""Single source of truth for multi-dataset paths & metadata (BUSI + Brain MRI)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.utils import (
    CLASS_NAMES as BUSI_CLASSES,
    DATA_RAW_DIR,
    OUTPUT_CKPT_DIR,
    OUTPUT_DATA_DIR,
    OUTPUT_RES_DIR,
)

BRAIN_DEFAULT_CLASSES = ["meningioma", "glioma", "pituitary"]


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    display_name: str
    modality_label: str
    raw_dir: Path
    manifest_csv: Path
    ckpt_dir: Path
    results_dir: Path
    smoke_results_dir: Path
    default_classes: List[str]
    target_desc: str


DATASET_SPECS: Dict[str, DatasetSpec] = {
    "busi": DatasetSpec(
        key="busi",
        display_name="BUSI (Breast Ultrasound)",
        modality_label="Breast Ultrasound",
        raw_dir=DATA_RAW_DIR,
        manifest_csv=OUTPUT_DATA_DIR / "busi_manifest.csv",
        ckpt_dir=OUTPUT_CKPT_DIR,
        results_dir=OUTPUT_RES_DIR,
        smoke_results_dir=OUTPUT_RES_DIR.parent / "results_smoke",
        default_classes=list(BUSI_CLASSES),
        target_desc="lesion",
    ),
    "brain_mri": DatasetSpec(
        key="brain_mri",
        display_name="Brain MRI (Tumor)",
        modality_label="Brain MRI",
        raw_dir=DATA_RAW_DIR / "brain_mri",
        manifest_csv=OUTPUT_DATA_DIR / "brain_mri_manifest.csv",
        ckpt_dir=OUTPUT_CKPT_DIR / "brain_mri",
        results_dir=OUTPUT_RES_DIR / "brain_mri",
        smoke_results_dir=OUTPUT_RES_DIR.parent / "results_smoke" / "brain_mri",
        default_classes=list(BRAIN_DEFAULT_CLASSES),
        target_desc="tumor",
    ),
}


def get_dataset_spec(dataset_key: str) -> DatasetSpec:
    if dataset_key not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset '{dataset_key}'. Choose from: {list(DATASET_SPECS)}")
    return DATASET_SPECS[dataset_key]


def get_class_names(spec: DatasetSpec, df: pd.DataFrame | None = None) -> List[str]:
    """Read ordered class names from manifest when available, else fallback to defaults."""
    if df is not None and not df.empty and {"label", "label_name"}.issubset(df.columns):
        pairs = df[["label", "label_name"]].drop_duplicates().sort_values("label")
        return pairs["label_name"].tolist()
    if spec.manifest_csv.exists():
        mdf = pd.read_csv(spec.manifest_csv)
        if {"label", "label_name"}.issubset(mdf.columns):
            pairs = mdf[["label", "label_name"]].drop_duplicates().sort_values("label")
            return pairs["label_name"].tolist()
    return list(spec.default_classes)
