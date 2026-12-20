"""HSV shadow-suppressed multi-seed region growing for unmarked road segmentation."""

from collections import deque
from dataclasses import dataclass
import time
from typing import Tuple

import cv2
import numpy as np


@dataclass
class SegmentationResult:
    """Outputs from the road segmentation pipeline."""

    binary_mask: np.ndarray                   # Full-res uint8 mask (0 = background, 255 = road)
    hsv_corrected: np.ndarray                 # Downscaled grayscale after HSV shadow/glare suppression
    overlay_bgr: np.ndarray                   # Full-res BGR image with segmented road highlighted
    seed_points: Tuple[Tuple[int, int], ...]  # (row, col) seeds on the downscaled grid
    runtime_ms: float


class RoadSegmenter:
    """Lightweight CPU road segmenter for unmarked roads under shadows and rain.

    Implements the Chapter 3 algorithm:
      1. Downscale (and optionally crop to the lower half ROI).
      2. Min-max normalize HSV channels to [0, 255] and suppress achromatic/glare pixels.
      3. Multi-seed 8-connected region growing from the road directly ahead of the vehicle.
      4. Dual 5x5 median filtering + morphological cleanup to seal paver texture holes
         while preserving larger obstacles inside the road.
    """

    def __init__(
        self,
        scale_factor: float = 0.2,
        tolerance: int = 4,
        rain_mode: bool = False,
        roi_lower_half: bool = False,
        seed_row_ratio: float = 0.86,
        seed_col_offsets: Tuple[float, ...] = (0.0, 0.04, -0.04, 0.08, -0.08, 0.12, -0.12),
        max_hole_area_ratio: float = 0.015,
    ) -> None:
        self.scale_factor = scale_factor
        self.tolerance = tolerance
        self.rain_mode = rain_mode
        self.roi_lower_half = roi_lower_half
        self.seed_row_ratio = seed_row_ratio
        self.seed_col_offsets = seed_col_offsets
        self.max_hole_area_ratio = max_hole_area_ratio

    def preprocess_hsv(self, bgr_small: np.ndarray) -> np.ndarray:
        """Apply HSV normalization and shadow/highlight suppression."""
        hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)

        # Independently stretch H, S, V to [0, 255] as in the 2022 implementation
        hsv_norm = np.empty_like(hsv)
        for ch in range(3):
            norm_ch = cv2.normalize(
                hsv[:, :, ch],
                None,
                alpha=0,
                beta=255,
                norm_type=cv2.NORM_MINMAX,
                dtype=cv2.CV_32F,
            )
            hsv_norm[:, :, ch] = np.clip(norm_ch, 0, 255).astype(np.uint8)

        h = hsv_norm[:, :, 0]
        s = hsv_norm[:, :, 1]
        v = hsv_norm[:, :, 2]

        # Clamp red hue wrap-around
        h[(h > 240) | (h < 10)] = 255
        # Zero unstable hue in achromatic / deep shadow / specular highlight regions
        h[s < 40] = 0
        h[(v < 30) | (v > 230)] = 0

        # Dry-weather bright surface boost (disabled during rain/wet-road glare)
        if not self.rain_mode:
            bright_mask = (
                (bgr_small[:, :, 0] > 165)
                & (bgr_small[:, :, 1] > 165)
                & (bgr_small[:, :, 2] > 165)
            )
            v[bright_mask] = 255

        # Preserves the 2022 weighted channel projection (0.114*H + 0.587*S + 0.299*V)
        # that homogenizes shadowed and wet road surfaces into a flat intensity band.
        return cv2.cvtColor(hsv_norm, cv2.COLOR_BGR2GRAY)

    def _grow_region(
        self,
        gray: np.ndarray,
        seeds: Tuple[Tuple[int, int], ...],
    ) -> np.ndarray:
        """Fast 8-connected BFS region growing from multiple road seeds."""
        rows, cols = gray.shape
        arr = gray.astype(np.int16)
        visited = np.zeros((rows, cols), dtype=bool)
        mask = np.zeros((rows, cols), dtype=np.uint8)
        tol = int(self.tolerance)

        neighbors = (
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        )

        for sr, sc in seeds:
            if not (0 <= sr < rows and 0 <= sc < cols) or visited[sr, sc]:
                continue

            visited[sr, sc] = True
            mask[sr, sc] = 255
            queue = deque([(sr, sc)])

            while queue:
                r, c = queue.popleft()
                val = int(arr[r, c])

                for dr, dc in neighbors:
                    nr = r + dr
                    nc = c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc]:
                        if abs(int(arr[nr, nc]) - val) < tol:
                            visited[nr, nc] = True
                            mask[nr, nc] = 255
                            queue.append((nr, nc))

        return mask

    def _clean_mask(
        self,
        raw_mask: np.ndarray,
        seeds: Tuple[Tuple[int, int], ...],
    ) -> np.ndarray:
        """Smooth paver noise, keep road connected to seeds, and fill tiny texture holes."""
        # Dual 5x5 median blur (from 2022 code) + morphological closing for paver gaps
        smooth = cv2.medianBlur(raw_mask, 5)
        smooth = cv2.medianBlur(smooth, 5)
        _, smooth = cv2.threshold(smooth, 127, 255, cv2.THRESH_BINARY)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        smooth = cv2.morphologyEx(smooth, cv2.MORPH_CLOSE, kernel)

        # Keep only connected component(s) touching the bottom road seeds
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(smooth, connectivity=8)
        if num_labels > 1:
            seed_labels = {
                int(labels[sr, sc])
                for sr, sc in seeds
                if 0 <= sr < labels.shape[0] and 0 <= sc < labels.shape[1] and labels[sr, sc] > 0
            }
            if seed_labels:
                keep = np.isin(labels, list(seed_labels))
                smooth = np.where(keep, 255, 0).astype(np.uint8)
            else:
                largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                smooth = np.where(labels == largest, 255, 0).astype(np.uint8)

        # Fill small internal texture holes while preserving larger obstacles in the lane
        inv = cv2.bitwise_not(smooth)
        h_labels_n, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
        max_hole_px = int(smooth.size * self.max_hole_area_ratio)
        rows, cols = smooth.shape

        for lbl in range(1, h_labels_n):
            area = int(h_stats[lbl, cv2.CC_STAT_AREA])
            left = int(h_stats[lbl, cv2.CC_STAT_LEFT])
            top = int(h_stats[lbl, cv2.CC_STAT_TOP])
            w = int(h_stats[lbl, cv2.CC_STAT_WIDTH])
            h = int(h_stats[lbl, cv2.CC_STAT_HEIGHT])
            touches_border = (left == 0) or (top == 0) or (left + w >= cols) or (top + h >= rows)

            if not touches_border and area <= max_hole_px:
                smooth[h_labels == lbl] = 255

        return smooth

    def segment(self, bgr_img: np.ndarray) -> SegmentationResult:
        """Segment the drivable road region from a single BGR frame."""
        t0 = time.perf_counter()

        orig_h, orig_w = bgr_img.shape[:2]
        roi_top = orig_h // 2 if self.roi_lower_half else 0
        work_img = bgr_img[roi_top:, :]
        work_h, work_w = work_img.shape[:2]

        small_w = max(32, int(round(work_w * self.scale_factor)))
        small_h = max(32, int(round(work_h * self.scale_factor)))
        bgr_small = cv2.resize(work_img, (small_w, small_h), interpolation=cv2.INTER_AREA)

        hsv_gray = self.preprocess_hsv(bgr_small)

        # Place automatic seeds across the road strip directly in front of the vehicle
        seed_row = int(np.clip(round(small_h * self.seed_row_ratio), 0, small_h - 1))
        seeds = tuple(
            (seed_row, int(np.clip(round(small_w * (0.5 + offset)), 0, small_w - 1)))
            for offset in self.seed_col_offsets
        )

        raw_mask = self._grow_region(hsv_gray, seeds)
        smooth_mask = self._clean_mask(raw_mask, seeds)

        # Upscale back to full frame coordinates
        upscaled_roi = cv2.resize(smooth_mask, (work_w, work_h), interpolation=cv2.INTER_NEAREST)
        full_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        full_mask[roi_top:, :] = upscaled_roi

        # Build clean semi-transparent green road overlay on the original BGR frame
        overlay = bgr_img.copy()
        road_pixels = full_mask > 0
        tint = np.zeros_like(bgr_img)
        tint[:, :] = (60, 220, 60)  # BGR green highlight
        overlay[road_pixels] = cv2.addWeighted(
            bgr_img[road_pixels], 0.55, tint[road_pixels], 0.45, 0
        )

        runtime_ms = (time.perf_counter() - t0) * 1000.0
        return SegmentationResult(
            binary_mask=full_mask,
            hsv_corrected=hsv_gray,
            overlay_bgr=overlay,
            seed_points=seeds,
            runtime_ms=runtime_ms,
        )