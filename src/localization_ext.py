"""Feature 6: Extended lesion localization (top-k IoU, pointing game, energy ratio)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from src.metrics import iou_and_dice

MaskLike = Union[np.ndarray, Sequence[np.ndarray]]


def merge_and_align_masks(masks: MaskLike, target_hw: Tuple[int, int], threshold: float = 0.5) -> np.ndarray:
    """Union-merge one or more binary/grayscale masks and resize via nearest-neighbor to target_hw."""
    if isinstance(masks, np.ndarray):
        mask_list = [masks]
    else:
        mask_list = list(masks)
    h, w = target_hw
    merged = np.zeros((h, w), dtype=bool)
    for m in mask_list:
        arr = np.asarray(m, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.shape != (h, w):
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST)
        thr = 127.0 if arr.max() > 1.0 else threshold
        merged |= arr > thr
    return merged


def compute_energy_ratio(heatmap: np.ndarray, mask_bool: np.ndarray) -> float:
    """Fraction of total positive attribution energy that falls inside the lesion mask."""
    hm = np.clip(np.asarray(heatmap, dtype=np.float64), 0.0, None)
    total = float(hm.sum())
    if total <= 1e-12:
        return 0.0
    return float(hm[mask_bool].sum() / total)


def evaluate_lesion_localization(
    heatmap_224: np.ndarray,
    masks: Optional[MaskLike],
    top_k_frac: float = 0.20,
) -> Optional[Dict[str, float]]:
    """Compute top-k IoU, pointing game hit, and lesion energy ratio (None if mask empty)."""
    if masks is None:
        return None
    hm = np.asarray(heatmap_224, dtype=np.float64)
    gt = merge_and_align_masks(masks, target_hw=hm.shape)
    if not gt.any():
        return None

    flat = hm.ravel()
    k = max(1, int(round(top_k_frac * len(flat))))
    pred = np.zeros(len(flat), dtype=bool)
    pred[np.argsort(flat)[-k:]] = True
    iou, dice = iou_and_dice(pred.reshape(hm.shape), gt)

    py, px = np.unravel_index(int(np.argmax(hm)), hm.shape)
    pg_hit = float(gt[py, px])
    energy = compute_energy_ratio(hm, gt)

    return {
        "iou_top20": float(iou),
        "dice_top20": float(dice),
        "pointing_game": pg_hit,
        "energy_ratio": energy,
        "mask_area_pct": 100.0 * float(gt.mean()),
    }


def verify_localization_ext_unit() -> None:
    """Synthetic unit checks for multi-lesion union, resolution resize, IoU, PG, and energy ratio."""
    # Exact 20% box match at mismatched resolution (50x50 mask -> 100x100 heatmap)
    m_small = np.zeros((50, 50), dtype=np.uint8)
    m_small[:10, :] = 255  # top 20%
    hm = np.zeros((100, 100), dtype=np.float32)
    hm[:20, :] = 1.0  # exact match after resize
    res = evaluate_lesion_localization(hm, m_small, top_k_frac=0.20)
    assert res is not None
    assert np.isclose(res["iou_top20"], 1.0)
    assert res["pointing_game"] == 1.0
    assert np.isclose(res["energy_ratio"], 1.0)

    # Multi-lesion union check (two disjoint boxes, all energy inside second box)
    m1 = np.zeros((100, 100), dtype=np.uint8); m1[10:20, 10:20] = 1
    m2 = np.zeros((100, 100), dtype=np.uint8); m2[70:80, 70:80] = 1
    hm2 = np.zeros((100, 100), dtype=np.float32); hm2[72:78, 72:78] = 1.0
    res2 = evaluate_lesion_localization(hm2, [m1, m2], top_k_frac=0.20)
    assert res2 is not None and res2["pointing_game"] == 1.0 and np.isclose(res2["energy_ratio"], 1.0)

    # Empty mask -> None
    assert evaluate_lesion_localization(hm2, np.zeros((100, 100), dtype=np.uint8)) is None
    print("[OK] Feature 6 extended localization unit checks passed (IoU, PG, energy, multi-lesion, resize).")
