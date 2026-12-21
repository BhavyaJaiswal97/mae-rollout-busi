"""Feature 5: Detect attribution mass on borders and bright ultrasound markers/overlays."""
from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np


def build_artifact_masks(
    img_gray_01: np.ndarray,
    border_frac: float = 0.08,
    bright_thresh: float = 0.90,
) -> Dict[str, np.ndarray]:
    """Return boolean masks for image border strip, bright markers, and their union."""
    img = np.asarray(img_gray_01, dtype=np.float32)
    h, w = img.shape
    bh = max(1, int(round(border_frac * h)))
    bw = max(1, int(round(border_frac * w)))

    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bh, :] = True
    border_mask[-bh:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True

    bright = (img >= bright_thresh).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    bright_mask = cv2.dilate(bright, kernel, iterations=1).astype(bool)

    return {
        "border": border_mask,
        "bright_marker": bright_mask,
        "combined": border_mask | bright_mask,
    }


def score_artifact_attribution(
    heatmap_224: np.ndarray,
    img_gray_01: np.ndarray,
    border_frac: float = 0.08,
    bright_thresh: float = 0.90,
    flag_threshold_pct: float = 25.0,
) -> Dict:
    """Compute percentage of total attribution energy inside border/artifact regions."""
    hm = np.clip(np.asarray(heatmap_224, dtype=np.float64), 0.0, None)
    assert hm.shape == img_gray_01.shape, f"Shape mismatch: {hm.shape} vs {img_gray_01.shape}"
    masks = build_artifact_masks(img_gray_01, border_frac=border_frac, bright_thresh=bright_thresh)
    total = float(hm.sum())
    if total <= 1e-12:
        border_pct = bright_pct = combined_pct = 0.0
    else:
        border_pct = 100.0 * float(hm[masks["border"]].sum()) / total
        bright_pct = 100.0 * float(hm[masks["bright_marker"]].sum()) / total
        combined_pct = 100.0 * float(hm[masks["combined"]].sum()) / total

    return {
        "border_pct": border_pct,
        "bright_marker_pct": bright_pct,
        "combined_pct": combined_pct,
        "artifact_area_pct": 100.0 * float(masks["combined"].mean()),
        "flagged": bool(combined_pct > flag_threshold_pct),
        "threshold_pct": float(flag_threshold_pct),
        "masks": masks,
    }


def crop_borders_and_resize(
    img_gray_01: np.ndarray,
    border_frac: float = 0.08,
    out_size: int = 224,
) -> np.ndarray:
    """Crop border_frac off each side and resize back to (out_size, out_size) grayscale [0,1]."""
    img = np.asarray(img_gray_01, dtype=np.float32)
    h, w = img.shape
    dh = min(h // 3, max(1, int(round(border_frac * h))))
    dw = min(w // 3, max(1, int(round(border_frac * w))))
    cropped = img[dh : h - dh, dw : w - dw]
    return np.clip(cv2.resize(cropped, (out_size, out_size), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)


def verify_artifact_unit() -> None:
    """Synthetic unit checks for exact border and bright-marker attribution percentages."""
    img = np.full((100, 100), 0.3, dtype=np.float32)
    # 1) All energy in top border row -> 100% border, flagged=True
    hm_border = np.zeros((100, 100), dtype=np.float32)
    hm_border[0, :] = 1.0
    r1 = score_artifact_attribution(hm_border, img, border_frac=0.10, bright_thresh=0.90, flag_threshold_pct=25.0)
    assert np.isclose(r1["border_pct"], 100.0) and r1["flagged"] is True

    # 2) All energy in dark center -> 0% artifact, flagged=False
    hm_center = np.zeros((100, 100), dtype=np.float32)
    hm_center[45:55, 45:55] = 1.0
    r2 = score_artifact_attribution(hm_center, img, border_frac=0.10, bright_thresh=0.90, flag_threshold_pct=25.0)
    assert np.isclose(r2["combined_pct"], 0.0) and r2["flagged"] is False

    # 3) Bright caliper dot inside center with attribution on it -> 100% bright_marker
    img[50, 50] = 1.0
    hm_dot = np.zeros((100, 100), dtype=np.float32)
    hm_dot[50, 50] = 1.0
    r3 = score_artifact_attribution(hm_dot, img, border_frac=0.10, bright_thresh=0.90, flag_threshold_pct=25.0)
    assert np.isclose(r3["bright_marker_pct"], 100.0) and r3["flagged"] is True

    cropped = crop_borders_and_resize(img, border_frac=0.10, out_size=224)
    assert cropped.shape == (224, 224)
    print("[OK] Feature 5 artifact-detector unit checks passed.")
