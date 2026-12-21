"""CLI runner for Brain MRI data preparation (supports Figshare .mat & class PNG folders)."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data_prep_brain import prepare_brain_mri_manifest, verify_brain_prep_unit
from src.dataset_registry import get_dataset_spec
from src.utils import DEFAULT_SEED, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, default=None, help="Optional Brain MRI zip archive")
    parser.add_argument("--max-hamming", type=int, default=6, help="pHash threshold for PNG folder mode")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--unit-test", action="store_true", help="Run synthetic unit checks only")
    args = parser.parse_args()

    set_seed(args.seed)
    if args.unit_test:
        verify_brain_prep_unit()
        return

    spec = get_dataset_spec("brain_mri")
    df, img_root = prepare_brain_mri_manifest(
        raw_dir=spec.raw_dir,
        manifest_csv=spec.manifest_csv,
        zip_path=args.zip,
        max_hamming=args.max_hamming,
        seed=args.seed,
        force_rebuild=args.force_rebuild,
    )
    print(f"Brain MRI image root: {img_root}")
    print("\n=== Split x Class counts ===")
    print(pd.crosstab(df["split"], df["label_name"], margins=True))
    print("\n=== Localization-eligible (non-empty mask) ===")
    print(pd.crosstab(df["split"], df["has_nonempty_mask"], margins=True))
    if (df["patient_id"] != "missing").any():
        print(f"\nUnique patients: {df['patient_id'].nunique()} (zero patient leakage verified)")
    else:
        print(f"\nUnique dup groups: {df['dup_group_id'].nunique()} / {len(df)} images")


if __name__ == "__main__":
    main()
