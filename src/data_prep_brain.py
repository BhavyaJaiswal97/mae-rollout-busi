"""Brain MRI ingestion supporting Cheng et al. Figshare (.mat) & class-folder PNGs.

Format A (recommended): Figshare Brain Tumor Dataset (Cheng et al.) MATLAB v7.3 `.mat` files
containing `cjdata/image`, `cjdata/tumorMask`, `cjdata/label` (1=meningioma, 2=glioma, 3=pituitary),
and `cjdata/PID` (real patient ID). Splits strictly by patient ID with zero leakage.

Format B: Pre-extracted class subfolders (e.g., Kaggle 4-class glioma/meningioma/pituitary/notumor),
with optional `*_mask.png` files. Uses exact sha256 + 64-bit pHash Union-Find clustering before splitting.

Note: Verify exact dataset citations (e.g., Cheng et al. Figshare dataset metadata) before submission.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import h5py
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from src.data_prep import IMAGE_EXTS, MASK_SUFFIX_RE, assign_duplicate_groups, compute_pairwise_hamming
from src.utils import DEFAULT_SEED

FIGSHARE_LABEL_MAP = {1: "meningioma", 2: "glioma", 3: "pituitary"}
KNOWN_MRI_CLASSES = {"meningioma", "glioma", "pituitary", "notumor", "no_tumor", "normal"}


def _canonical_cls_name(raw: str) -> str:
    low = raw.strip().lower()
    if low in ("no_tumor", "no tumor"):
        return "notumor"
    return low


def _decode_mat_pid(pid_ds) -> str:
    arr = np.asarray(pid_ds)
    chars = []
    for v in arr.ravel():
        iv = int(v)
        if 32 <= iv <= 126:
            chars.append(chr(iv))
    return "".join(chars).strip() or "unknown_pid"


def _normalize_slice_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Robust 0.5-99.5 percentile rescale for MRI intensity slices."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3:
        a = a.squeeze()
    lo, hi = np.percentile(a, [0.5, 99.5])
    if hi - lo < 1e-6:
        lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-6:
        return np.zeros(a.shape, dtype=np.uint8)
    scaled = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    return (scaled * 255.0).round().astype(np.uint8)


def _hash_gray_uint8(arr: np.ndarray) -> Tuple[str, str, np.ndarray]:
    h, w = arr.shape
    sha = hashlib.sha256(arr.tobytes() + f"{h}x{w}".encode()).hexdigest()
    ph = imagehash.phash(Image.fromarray(arr), hash_size=8)
    return sha, str(ph), ph.hash.flatten().astype(np.uint8)


def find_brain_image_root(search_dir: Path) -> Optional[Path]:
    """Find directory holding extracted Brain MRI class folders (or raw PNG class folders)."""
    if not search_dir.exists():
        return None
    extracted = search_dir / "extracted"
    if extracted.exists():
        subs = {_canonical_cls_name(p.name) for p in extracted.iterdir() if p.is_dir()}
        if len(subs & KNOWN_MRI_CLASSES) >= 2:
            return extracted
    for cand in [search_dir] + sorted(p for p in search_dir.rglob("*") if p.is_dir()):
        if cand.name == "extracted":
            continue
        subs = {_canonical_cls_name(p.name) for p in cand.iterdir() if p.is_dir()}
        if len(subs & KNOWN_MRI_CLASSES) >= 2:
            return cand
    return None


def _extract_figshare_mats(mat_files: List[Path], out_root: Path) -> Tuple[pd.DataFrame, np.ndarray]:
    """Convert Cheng et al. MATLAB v7.3 .mat slices to PNG + mask PNG and build metadata."""
    records: List[Dict] = []
    bits_list: List[np.ndarray] = []

    for cls_name in FIGSHARE_LABEL_MAP.values():
        (out_root / cls_name).mkdir(parents=True, exist_ok=True)

    for mp in sorted(mat_files):
        try:
            with h5py.File(mp, "r") as f:
                cj = f["cjdata"]
                label_int = int(np.asarray(cj["label"]).squeeze())
                if label_int not in FIGSHARE_LABEL_MAP:
                    continue
                cls_name = FIGSHARE_LABEL_MAP[label_int]
                pid = _decode_mat_pid(cj["PID"])
                # MATLAB HDF5 arrays are stored transposed relative to C order
                img_u8 = _normalize_slice_to_uint8(np.asarray(cj["image"]).T)
                mask_raw = np.asarray(cj["tumorMask"]).T
                mask_u8 = (mask_raw > 0).astype(np.uint8) * 255
        except Exception as exc:
            print(f"[WARN] Skipping unreadable .mat file {mp.name}: {exc}")
            continue

        stem = mp.stem
        img_out = out_root / cls_name / f"{stem}.png"
        msk_out = out_root / cls_name / f"{stem}_mask.png"
        if not img_out.exists():
            cv2.imwrite(str(img_out), img_u8)
        if not msk_out.exists():
            cv2.imwrite(str(msk_out), mask_u8)

        sha, ph, bits = _hash_gray_uint8(img_u8)
        area_frac = float((mask_u8 > 127).mean())
        records.append(
            {
                "sample_id": f"{cls_name}/{stem}",
                "image_rel_path": img_out.relative_to(out_root).as_posix(),
                "mask_rel_paths": json.dumps([msk_out.relative_to(out_root).as_posix()]),
                "label_name": cls_name,
                "num_masks": 1,
                "has_nonempty_mask": bool(area_frac > 0.0),
                "mask_area_frac": round(area_frac, 6),
                "height": int(img_u8.shape[0]),
                "width": int(img_u8.shape[1]),
                "sha256": sha,
                "phash": ph,
                "patient_id": pid,
            }
        )
        bits_list.append(bits)

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("No valid Figshare .mat slices could be parsed.")
    ordered_classes = [c for c in ["meningioma", "glioma", "pituitary"] if c in set(df["label_name"])]
    c2i = {c: i for i, c in enumerate(ordered_classes)}
    df["label"] = df["label_name"].map(c2i)
    unique_pids = {p: i for i, p in enumerate(sorted(df["patient_id"].unique()))}
    df["dup_group_id"] = df["patient_id"].map(unique_pids)
    df["dup_group_size"] = df["dup_group_id"].map(df.groupby("dup_group_id").size())
    df["has_label_conflict"] = df["dup_group_id"].map(df.groupby("dup_group_id")["label"].nunique()) > 1
    bits_arr = np.stack(bits_list, axis=0)
    return df.reset_index(drop=True), bits_arr


def _scan_png_folders(img_root: Path, max_hamming: int = 6) -> Tuple[pd.DataFrame, np.ndarray]:
    """Scan Brain MRI class subfolders (e.g. Kaggle 4-class) with optional *_mask.png pairing."""
    cls_dirs = sorted(p for p in img_root.iterdir() if p.is_dir() and _canonical_cls_name(p.name) in KNOWN_MRI_CLASSES)
    if len(cls_dirs) < 2:
        raise FileNotFoundError(f"Expected >=2 Brain MRI class folders under {img_root}")

    records: List[Dict] = []
    bits_list: List[np.ndarray] = []

    for cdir in cls_dirs:
        cls_name = _canonical_cls_name(cdir.name)
        files = sorted(p for p in cdir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        base_images: Dict[str, Path] = {}
        masks_by_stem: Dict[str, List[Path]] = defaultdict(list)

        for f in files:
            m = MASK_SUFFIX_RE.search(f.stem)
            if m:
                masks_by_stem[f.stem[: m.start()].strip()].append(f)
            else:
                base_images[f.stem.strip()] = f

        for stem, ip in sorted(base_images.items()):
            mps = sorted(masks_by_stem.get(stem, []))
            with Image.open(ip) as im:
                gray = np.asarray(im.convert("L"), dtype=np.uint8)
            sha, ph, bits = _hash_gray_uint8(gray)
            area_frac = 0.0
            has_mask = False
            if mps:
                merged = np.zeros(gray.shape, dtype=bool)
                for mp in mps:
                    mm = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                    if mm is not None:
                        if mm.shape != gray.shape:
                            mm = cv2.resize(mm, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
                        merged |= mm > 127
                area_frac = float(merged.mean())
                has_mask = bool(area_frac > 0.0)
            records.append(
                {
                    "sample_id": f"{cls_name}/{stem}",
                    "image_rel_path": ip.relative_to(img_root).as_posix(),
                    "mask_rel_paths": json.dumps([mp.relative_to(img_root).as_posix() for mp in mps]),
                    "label_name": cls_name,
                    "num_masks": len(mps),
                    "has_nonempty_mask": has_mask,
                    "mask_area_frac": round(area_frac, 6),
                    "height": int(gray.shape[0]),
                    "width": int(gray.shape[1]),
                    "sha256": sha,
                    "phash": ph,
                    "patient_id": "missing",
                }
            )
            bits_list.append(bits)

    df = pd.DataFrame(records).reset_index(drop=True)
    uniq = sorted(df["label_name"].unique())
    ordered = [c for c in ("notumor", "normal") if c in uniq] + [c for c in uniq if c not in ("notumor", "normal")]
    df["label"] = df["label_name"].map({c: i for i, c in enumerate(ordered)})
    bits_arr = np.stack(bits_list, axis=0)
    dists = compute_pairwise_hamming(bits_arr)
    df = assign_duplicate_groups(df, dists, max_hamming=max_hamming)
    return df, dists


def stratified_group_split_brain(df: pd.DataFrame, seed: int = DEFAULT_SEED, n_folds: int = 20) -> pd.DataFrame:
    df = df.copy()
    min_cls = int(df["label"].value_counts().min())
    eff_folds = max(3, min(n_folds, min_cls))
    val_f = max(1, int(round(0.15 * eff_folds)))
    test_f = max(1, int(round(0.15 * eff_folds)))
    sgkf = StratifiedGroupKFold(n_splits=eff_folds, shuffle=True, random_state=seed)
    fold_ids = np.full(len(df), -1, dtype=int)
    for fold, (_, idx) in enumerate(sgkf.split(df, df["label"], groups=df["dup_group_id"])):
        fold_ids[idx] = fold
    assert (fold_ids >= 0).all()
    split = np.full(len(df), "train", dtype=object)
    split[fold_ids < test_f] = "test"
    split[(fold_ids >= test_f) & (fold_ids < test_f + val_f)] = "val"
    df["fold"] = fold_ids
    df["split"] = split
    return df


def verify_brain_manifest(df: pd.DataFrame) -> None:
    leaked_grp = (df.groupby("dup_group_id")["split"].nunique() > 1).sum()
    assert leaked_grp == 0, f"Group/patient leakage detected: {leaked_grp} group(s) span >1 split!"
    if (df["patient_id"] != "missing").any():
        leaked_pid = (df.groupby("patient_id")["split"].nunique() > 1).sum()
        assert leaked_pid == 0, f"Patient leakage detected: {leaked_pid} patient(s) span >1 split!"
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp]
        assert len(sub) > 0, f"Split '{sp}' is empty."
    print(f"Brain MRI manifest checks passed ({len(df)} slices, {df['dup_group_id'].nunique()} groups).")


def prepare_brain_mri_manifest(
    raw_dir: Path,
    manifest_csv: Path,
    zip_path: Optional[Path] = None,
    max_hamming: int = 6,
    seed: int = DEFAULT_SEED,
    force_rebuild: bool = False,
) -> Tuple[pd.DataFrame, Path]:
    """Build or load Brain MRI manifest (auto-detects Figshare .mat or class-folder PNGs)."""
    if manifest_csv.exists() and not force_rebuild:
        df = pd.read_csv(manifest_csv)
        img_root = find_brain_image_root(raw_dir)
        if img_root is not None:
            print(f"Loaded existing Brain MRI manifest: {manifest_csv}")
            return df, img_root

    raw_dir.mkdir(parents=True, exist_ok=True)
    if zip_path is not None and Path(zip_path).exists():
        print(f"Extracting {zip_path} -> {raw_dir} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)

    mat_files = sorted(raw_dir.rglob("*.mat"))
    if mat_files:
        out_root = raw_dir / "extracted"
        print(f"Detected {len(mat_files)} Figshare/Cheng .mat slices; converting to PNG + mask...")
        df, bits = _extract_figshare_mats(mat_files, out_root)
        dists = compute_pairwise_hamming(bits)
        img_root = out_root
    else:
        img_root = find_brain_image_root(raw_dir)
        if img_root is None:
            raise FileNotFoundError(
                f"No Brain MRI dataset found under {raw_dir}.\n"
                "Option A (recommended, includes tumor masks + patient IDs):\n"
                "  Download the Cheng et al. Figshare Brain Tumor Dataset (.mat files) and run:\n"
                "    python run_brain_prep.py --zip /path/to/brain_mri.zip\n"
                "Option B (classification PNG folders: glioma/meningioma/pituitary/notumor):\n"
                "  Extract or pass --zip /path/to/kaggle_brain_mri.zip"
            )
        print(f"Detected class-folder Brain MRI layout under: {img_root}")
        df, dists = _scan_png_folders(img_root, max_hamming=max_hamming)

    df = stratified_group_split_brain(df, seed=seed)
    verify_brain_manifest(df)
    manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest_csv, index=False)
    np.save(manifest_csv.with_suffix(".phash_dists.npy"), dists)
    print(f"Saved Brain MRI manifest ({len(df)} images) -> {manifest_csv}")
    return df, img_root


def verify_brain_prep_unit() -> None:
    """Synthetic unit check for both Figshare .mat (patient split) and PNG-folder layouts."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Test 1: Synthetic Figshare MATLAB v7.3 .mat slices across 24 patients (3 classes)
        mat_dir = tmp / "fig_raw"
        mat_dir.mkdir()
        rng = np.random.default_rng(0)
        for pid_i in range(24):
            lbl = (pid_i % 3) + 1
            for s_i in range(2):
                fp = mat_dir / f"p{pid_i:02d}_s{s_i}.mat"
                img = rng.integers(0, 4096, size=(64, 64), dtype=np.uint16)
                msk = np.zeros((64, 64), dtype=np.uint8)
                msk[20:40, 20:40] = 1
                with h5py.File(fp, "w") as hf:
                    g = hf.create_group("cjdata")
                    g.create_dataset("label", data=np.array([[lbl]], dtype=np.float64))
                    g.create_dataset("PID", data=np.array([ord(ch) for ch in f"PAT{pid_i:02d}"], dtype=np.uint16))
                    g.create_dataset("image", data=img.T)
                    g.create_dataset("tumorMask", data=msk.T)

        df_mat, _ = prepare_brain_mri_manifest(mat_dir, tmp / "mat_manifest.csv", force_rebuild=True)
        assert len(df_mat) == 48 and df_mat["has_nonempty_mask"].all()
        assert (df_mat.groupby("patient_id")["split"].nunique() == 1).all()

        # Test 2: Synthetic PNG folder layout (4 classes, no masks)
        png_dir = tmp / "png_raw"
        for c_idx, cname in enumerate(["notumor", "glioma", "meningioma", "pituitary"]):
            (png_dir / cname).mkdir(parents=True)
            for k in range(10):
                arr = rng.integers(0, 255, size=(64, 64), dtype=np.uint8)
                cv2.imwrite(str(png_dir / cname / f"img_{c_idx}_{k}.png"), arr)
        df_png, _ = prepare_brain_mri_manifest(png_dir, tmp / "png_manifest.csv", force_rebuild=True)
        assert len(df_png) == 40 and not df_png["has_nonempty_mask"].any()
        assert set(df_png["label_name"].unique()) == {"notumor", "glioma", "meningioma", "pituitary"}

    print("[OK] Brain MRI data-prep unit checks passed (Figshare .mat patient split + PNG folder mode).")
