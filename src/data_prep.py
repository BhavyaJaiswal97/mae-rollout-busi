"""BUSI dataset ingestion, mask merging, duplicate detection, and stratified group split."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from src.utils import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_SEED

MASK_SUFFIX_RE = re.compile(r"_mask(?:_\d+)?$", re.IGNORECASE)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def find_busi_root(search_dir: Path) -> Optional[Path]:
    """Locate the directory directly containing normal/, benign/, and malignant/."""
    required = set(CLASS_NAMES)
    if search_dir.exists():
        direct = {p.name.lower() for p in search_dir.iterdir() if p.is_dir()}
        if required.issubset(direct):
            return search_dir
        for candidate in search_dir.rglob("*"):
            if candidate.is_dir():
                sub = {p.name.lower() for p in candidate.iterdir() if p.is_dir()}
                if required.issubset(sub):
                    return candidate
    return None


def prepare_busi_files(
    raw_dir: Path,
    zip_path: Optional[Path] = None,
    kaggle_dataset: str = "aryashah2k/breast-ultrasound-images-dataset",
) -> Path:
    """Ensure BUSI exists under raw_dir and return the folder with class subdirs.

    Priority: (1) already extracted in raw_dir, (2) zip_path, (3) kagglehub download.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    found = find_busi_root(raw_dir)
    if found is not None:
        return found

    if zip_path is not None and Path(zip_path).exists():
        print(f"Extracting {zip_path} -> {raw_dir} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)
        found = find_busi_root(raw_dir)
        if found is not None:
            return found

    try:
        import kagglehub

        print(f"Downloading {kaggle_dataset} via kagglehub ...")
        dl_path = Path(kagglehub.dataset_download(kaggle_dataset))
        src_root = find_busi_root(dl_path)
        if src_root is None:
            raise FileNotFoundError(
                f"Downloaded {dl_path}, but could not find {CLASS_NAMES} subfolders."
            )
        target = raw_dir / "Dataset_BUSI_with_GT"
        if not target.exists():
            shutil.copytree(src_root, target)
        return target
    except Exception as exc:
        raise RuntimeError(
            "Could not locate or download BUSI automatically.\n"
            "Download manually from https://scholar.cu.edu.eg/?q=afhmmy/pages/dataset "
            "or Kaggle, then run:\n"
            "  python run_data_prep.py --zip /path/to/busi.zip\n"
            "(On WSL2, Windows Downloads are at /mnt/c/Users/<YourUser>/Downloads/)"
        ) from exc


def load_merged_mask(
    mask_paths: List[Path],
    expected_hw: Tuple[int, int],
    threshold: int = 127,
) -> np.ndarray:
    """Load and union-merge one or more BUSI binary masks into a uint8 {0, 1} array."""
    h, w = expected_hw
    merged = np.zeros((h, w), dtype=bool)
    for mp in mask_paths:
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise IOError(f"Failed to read mask: {mp}")
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        merged |= m > threshold
    return merged.astype(np.uint8)


def _compute_image_hashes(img_path: Path) -> Tuple[str, str, np.ndarray, Tuple[int, int]]:
    """Return (sha256_hex, phash_hex, phash_bits[64], (height, width))."""
    with Image.open(img_path) as im:
        gray = im.convert("L")
        w, h = gray.size
        arr = np.asarray(gray, dtype=np.uint8)
        sha256_hex = hashlib.sha256(arr.tobytes() + f"{h}x{w}".encode()).hexdigest()
        ph = imagehash.phash(gray, hash_size=8)
        bits = ph.hash.flatten().astype(np.uint8)
    return sha256_hex, str(ph), bits, (h, w)


def compute_pairwise_hamming(bits: np.ndarray) -> np.ndarray:
    """Exact pairwise Hamming distance matrix for binary rows (N, D)."""
    b = bits.astype(np.float32)  # exact dot products for D <= 64
    sums = b.sum(axis=1)
    dists = sums[:, None] + sums[None, :] - 2.0 * (b @ b.T)
    dists = np.rint(dists).astype(np.int32)
    np.fill_diagonal(dists, 0)
    return np.maximum(dists, 0)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def scan_busi(busi_root: Path) -> Tuple[pd.DataFrame, np.ndarray]:
    """Scan BUSI class folders, pair images with all masks, and hash images."""
    records: List[Dict] = []
    bits_list: List[np.ndarray] = []

    for cls_name in CLASS_NAMES:
        cls_dir = next(
            (p for p in busi_root.iterdir() if p.is_dir() and p.name.lower() == cls_name),
            None,
        )
        if cls_dir is None:
            raise FileNotFoundError(f"Missing class folder '{cls_name}' under {busi_root}")

        files = sorted(p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        base_images: Dict[str, Path] = {}
        masks_by_stem: Dict[str, List[Path]] = defaultdict(list)

        for f in files:
            m = MASK_SUFFIX_RE.search(f.stem)
            if m:
                base_stem = f.stem[: m.start()].strip()
                masks_by_stem[base_stem].append(f)
            else:
                base_images[f.stem.strip()] = f

        for stem, img_path in sorted(base_images.items()):
            mask_paths = sorted(masks_by_stem.get(stem, []))
            sha256_hex, phash_hex, bits, (h, w) = _compute_image_hashes(img_path)

            if mask_paths:
                merged = load_merged_mask(mask_paths, expected_hw=(h, w))
                area_frac = float(merged.mean())
                has_nonempty_mask = bool(area_frac > 0.0)
            else:
                area_frac = 0.0
                has_nonempty_mask = False

            records.append(
                {
                    "sample_id": f"{cls_name}/{stem}",
                    "image_rel_path": img_path.relative_to(busi_root).as_posix(),
                    "mask_rel_paths": json.dumps([mp.relative_to(busi_root).as_posix() for mp in mask_paths]),
                    "label_name": cls_name,
                    "label": CLASS_TO_IDX[cls_name],
                    "num_masks": len(mask_paths),
                    "has_nonempty_mask": has_nonempty_mask,
                    "mask_area_frac": round(area_frac, 6),
                    "height": h,
                    "width": w,
                    "sha256": sha256_hex,
                    "phash": phash_hex,
                }
            )
            bits_list.append(bits)

    df = pd.DataFrame(records).reset_index(drop=True)
    bits_arr = np.stack(bits_list, axis=0) if bits_list else np.zeros((0, 64), dtype=np.uint8)
    return df, bits_arr


def assign_duplicate_groups(
    df: pd.DataFrame,
    dist_matrix: np.ndarray,
    max_hamming: int = 6,
) -> pd.DataFrame:
    """Cluster exact (sha256) and perceptual-hash near-duplicates via Union-Find."""
    df = df.copy()
    n = len(df)
    uf = _UnionFind(n)

    sha_seen: Dict[str, int] = {}
    for i, h in enumerate(df["sha256"]):
        if h in sha_seen:
            uf.union(i, sha_seen[h])
        else:
            sha_seen[h] = i

    tri_i, tri_j = np.triu_indices(n, k=1)
    keep = dist_matrix[tri_i, tri_j] <= max_hamming
    for i, j in zip(tri_i[keep].tolist(), tri_j[keep].tolist()):
        uf.union(i, j)

    roots = [uf.find(i) for i in range(n)]
    unique_roots = {r: gid for gid, r in enumerate(sorted(set(roots)))}
    df["dup_group_id"] = [unique_roots[r] for r in roots]

    group_nlabels = df.groupby("dup_group_id")["label"].nunique()
    group_sizes = df.groupby("dup_group_id").size()
    df["dup_group_size"] = df["dup_group_id"].map(group_sizes)
    df["has_label_conflict"] = df["dup_group_id"].map(group_nlabels) > 1
    return df


def find_candidate_pairs(
    df: pd.DataFrame,
    dist_matrix: np.ndarray,
    lo: int = 0,
    hi: int = 12,
    max_pairs: int = 24,
) -> pd.DataFrame:
    """List closest image pairs with Hamming distance in [lo, hi] for threshold inspection."""
    tri_i, tri_j = np.triu_indices(len(df), k=1)
    dvals = dist_matrix[tri_i, tri_j]
    keep = (dvals >= lo) & (dvals <= hi)
    rows = []
    for i, j, d in zip(tri_i[keep].tolist(), tri_j[keep].tolist(), dvals[keep].tolist()):
        if True:
            rows.append(
                {
                    "idx_a": i,
                    "idx_b": j,
                    "sample_a": df.at[i, "sample_id"],
                    "sample_b": df.at[j, "sample_id"],
                    "label_a": df.at[i, "label_name"],
                    "label_b": df.at[j, "label_name"],
                    "hamming": d,
                    "exact_match": bool(df.at[i, "sha256"] == df.at[j, "sha256"]),
                }
            )
    pairs = pd.DataFrame(rows)
    if not pairs.empty:
        pairs = pairs.sort_values(["hamming", "sample_a"]).head(max_pairs).reset_index(drop=True)
    return pairs


def stratified_group_split(
    df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    n_folds: int = 20,
    val_folds: int = 3,
    test_folds: int = 3,
) -> pd.DataFrame:
    """Assign 70/15/15 train/val/test splits keeping duplicate groups intact.

    Uses StratifiedGroupKFold(n_splits=20): 14 folds -> train, 3 -> val, 3 -> test.
    """
    df = df.copy()
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_ids = np.full(len(df), -1, dtype=int)
    for fold, (_, idx) in enumerate(sgkf.split(df, df["label"], groups=df["dup_group_id"])):
        fold_ids[idx] = fold
    assert (fold_ids >= 0).all(), "Unassigned sample found in split."

    split = np.full(len(df), "train", dtype=object)
    split[fold_ids < test_folds] = "test"
    split[(fold_ids >= test_folds) & (fold_ids < test_folds + val_folds)] = "val"
    df["fold"] = fold_ids
    df["split"] = split
    return df


def verify_manifest(df: pd.DataFrame) -> None:
    """Run hard sanity checks on the finalized BUSI manifest."""
    group_splits = df.groupby("dup_group_id")["split"].nunique()
    leaked = group_splits[group_splits > 1]
    assert len(leaked) == 0, f"Leakage detected! {len(leaked)} dup groups span >1 split."

    sha_splits = df.groupby("sha256")["split"].nunique()
    assert (sha_splits == 1).all(), "Exact duplicate image spans multiple splits!"

    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp]
        assert len(sub) > 0, f"Split '{sp}' is empty."
        assert set(sub["label_name"].unique()) == set(CLASS_NAMES), f"Split '{sp}' missing a class."

    normal_nonempty = df[(df["label_name"] == "normal") & (df["has_nonempty_mask"])]
    if len(normal_nonempty) > 0:
        print(f"[WARN] {len(normal_nonempty)} 'normal' image(s) have non-empty masks—inspect them!")
    lesion_empty = df[(df["label_name"] != "normal") & (~df["has_nonempty_mask"])]
    if len(lesion_empty) > 0:
        print(f"[WARN] {len(lesion_empty)} benign/malignant image(s) have empty/missing masks—inspect them!")

    conflicts = df[df["has_label_conflict"]]
    if len(conflicts) > 0:
        print(
            f"[WARN] {conflicts['dup_group_id'].nunique()} duplicate group(s) "
            f"({len(conflicts)} images) have conflicting labels!"
        )
        print(conflicts[["sample_id", "dup_group_id", "label_name", "split"]].to_string(index=False))

    print("Manifest checks passed.")


def build_or_load_manifest(
    busi_root: Path,
    manifest_csv: Path,
    max_hamming: int = 6,
    seed: int = DEFAULT_SEED,
    force_rebuild: bool = False,
) -> Tuple[pd.DataFrame, Optional[np.ndarray]]:
    """Load saved manifest for resumability, or build + save it from scratch."""
    dist_cache = manifest_csv.with_suffix(".phash_dists.npy")
    if manifest_csv.exists() and not force_rebuild:
        print(f"Loaded existing manifest: {manifest_csv}")
        df = pd.read_csv(manifest_csv)
        dists = np.load(dist_cache) if dist_cache.exists() else None
        return df, dists

    df, bits = scan_busi(busi_root)
    dists = compute_pairwise_hamming(bits)
    df = assign_duplicate_groups(df, dists, max_hamming=max_hamming)
    df = stratified_group_split(df, seed=seed)
    verify_manifest(df)

    manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest_csv, index=False)
    np.save(dist_cache, dists)
    print(f"Saved manifest ({len(df)} images) -> {manifest_csv}")
    return df, dists
