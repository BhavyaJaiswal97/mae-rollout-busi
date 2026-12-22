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


def detect_crop_box(
    img_gray_01: np.ndarray,
    max_crop_frac: float = 0.18,
    dark_mean_thr: float = 0.06,
    bright_max_ratio: float = 0.90,
    bright_std_thr: float = 0.12,
    bright_px_frac_thr: float = 0.35,
    safety_margin_px: int = 4,
) -> Tuple[int, int, int, int]:
    """Detect (top, bottom, left, right) stripping dark borders & low-variance bright scale bars."""
    img = np.asarray(img_gray_01, dtype=np.float32)
    h, w = img.shape
    max_h = max(1, int(round(max_crop_frac * h)))
    max_w = max(1, int(round(max_crop_frac * w)))
    img_max = max(float(img.max()), 1e-6)
    bright_thr = max(0.75, bright_max_ratio * img_max)

    def _is_artifact_line(line: np.ndarray) -> bool:
        m = float(line.mean())
        s = float(line.std())
        bf = float((line >= 0.90).mean())
        # Dark uniform scanner frame
        if m <= dark_mean_thr and s <= 0.08:
            return True
        # Bright vertical/horizontal bar: mean > 90% of image max AND low variance
        if m >= bright_thr and s <= bright_std_thr:
            return True
        # Scale bar dotted with dense bright tick marks
        if bf >= bright_px_frac_thr:
            return True
        return False

    top = 0
    while top < max_h and _is_artifact_line(img[top, :]):
        top += 1
    bot = h
    while (h - bot) < max_h and _is_artifact_line(img[bot - 1, :]):
        bot -= 1
    left = 0
    while left < max_w and _is_artifact_line(img[top:bot, left]):
        left += 1
    right = w
    while (w - right) < max_w and _is_artifact_line(img[top:bot, right - 1]):
        right -= 1

    # Add small safety margin ONLY on edges where an artifact was actually detected
    if top > 0:
        top = min(max_h, top + safety_margin_px)
    if bot < h:
        bot = max(h - max_h, bot - safety_margin_px)
    if left > 0:
        left = min(max_w, left + safety_margin_px)
    if right < w:
        right = max(w - max_w, right - safety_margin_px)

    if bot - top < h // 2 or right - left < w // 2:
        return 0, h, 0, w
    return top, bot, left, right


def auto_crop_borders_and_bars(
    img_gray_01: np.ndarray,
    mask: np.ndarray | None = None,
    out_size: int = 224,
    max_crop_frac: float = 0.18,
    min_trim_px: int = 0,
) -> Tuple[np.ndarray, np.ndarray | None, Tuple[int, int, int, int]]:
    """Crop detected dark borders & bright scale bars identically on image and optional mask, resizing to out_size."""
    img = np.asarray(img_gray_01, dtype=np.float32)
    h, w = img.shape
    t, b, l, r = detect_crop_box(img, max_crop_frac=max_crop_frac)
    if min_trim_px > 0:
        t = max(t, min_trim_px)
        b = min(b, h - min_trim_px)
        l = max(l, min_trim_px)
        r = min(r, w - min_trim_px)
    cropped = img[t:b, l:r]
    img_out = np.clip(cv2.resize(cropped, (out_size, out_size), interpolation=cv2.INTER_CUBIC), 0.0, 1.0).astype(np.float32)

    mask_out = None
    if mask is not None:
        ma = np.asarray(mask, dtype=np.uint8)
        if ma.shape != (h, w):
            ma = cv2.resize(ma, (w, h), interpolation=cv2.INTER_NEAREST)
        mc = ma[t:b, l:r]
        mask_out = cv2.resize(mc, (out_size, out_size), interpolation=cv2.INTER_NEAREST).astype(np.uint8)
    return img_out, mask_out, (t, b, l, r)


def artifact_report(
    heatmap_224: np.ndarray,
    img_gray_01: np.ndarray,
    border_frac: float = 0.08,
    bright_thresh: float = 0.90,
    flag_threshold_pct: float = 30.0,
) -> Dict:
    """Wrapper matching metrics.artifact_report contract; flags when artifact mass > 30%."""
    return score_artifact_attribution(
        heatmap_224=heatmap_224,
        img_gray_01=img_gray_01,
        border_frac=border_frac,
        bright_thresh=bright_thresh,
        flag_threshold_pct=flag_threshold_pct,
    )
