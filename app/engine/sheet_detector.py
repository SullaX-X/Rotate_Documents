from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class SheetDetection:
    """Result of locating the physical document sheet inside a raw flatbed scan."""

    box_px: tuple[int, int, int, int]  # (x, y, w, h) in original image coords
    spine_x: int | None
    lid_sides: tuple[bool, bool, bool, bool]  # (top, bottom, left, right)
    has_lid: bool


class FlatbedSheetDetector:
    """Isolates the target page from raw flatbed scans of open bound folders.

    Handles:
    - Open-lid scanner background strips on top / bottom / right / left (including
      asymmetric lamp glare where one side is bright and the opposite is silver-gray).
    - Bound-folder left vertical spine crease, brown inside folder cover, or blank
      previous-page stub (only triggered when a flatbed scanner lid is detected, so
      already-cropped single documents are never mistakenly trimmed).
    """

    @staticmethod
    def _build_sharp_ink_mask(gray: np.ndarray, hsv: np.ndarray) -> np.ndarray:
        blur_small = cv2.GaussianBlur(gray, (5, 5), 0)
        hp = cv2.subtract(blur_small, gray)
        sh, sw = gray.shape[:2]
        k_bg = max(15, (min(sh, sw) // 20) | 1)
        bg_l = cv2.morphologyEx(
            gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg, k_bg))
        )
        dark_l = cv2.subtract(bg_l, gray)
        sat = hsv[:, :, 1]
        sat_med = float(np.median(sat))
        ink = (
            (hp >= 7)
            | ((dark_l >= 28) & (hp >= 3))
            | ((sat >= sat_med + 30.0) & (gray < 245))
        ).astype(np.uint8)
        return cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    @classmethod
    def detect(cls, img_bgr: np.ndarray, remove_spine: bool = True) -> SheetDetection:
        orig_h, orig_w = img_bgr.shape[:2]
        if orig_h < 80 or orig_w < 80:
            return SheetDetection((0, 0, orig_w, orig_h), None, (False, False, False, False), False)

        scale = min(1.0, 900.0 / float(max(orig_h, orig_w)))
        sw = max(1, int(round(orig_w * scale)))
        sh = max(1, int(round(orig_h * scale)))
        small = (
            cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else img_bgr
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        ink = cls._build_sharp_ink_mask(gray, hsv)

        row_p75 = np.percentile(gray, 75, axis=1)
        row_p50 = np.percentile(gray, 50, axis=1)
        row_ink = ink.mean(axis=1)

        mid_slice = row_p75[int(sh * 0.15) : int(sh * 0.65)]
        paper_surf = float(np.percentile(mid_slice, 75)) if mid_slice.size else 245.0

        y_top, y_bot = 0, sh
        x_left, x_right = 0, sw

        # 1. Bottom scanner lid (handles asymmetric glare via right_p70)
        has_bot_lid = (
            float(np.median(row_p50[int(sh * 0.88) :])) < paper_surf - 18.0
            and float(row_ink[int(sh * 0.85) :].max()) < 0.015
        )
        if has_bot_lid:
            y = sh - 1
            while y > int(sh * 0.45):
                right_p70 = float(np.percentile(gray[y, int(sw * 0.35) :], 70))
                if row_ink[y] < 0.008 and (
                    row_p50[y] < paper_surf - 14.0 or right_p70 < paper_surf - 16.0
                ):
                    y -= 1
                else:
                    break
            if y < sh - int(sh * 0.04):
                y_bot = min(sh, y + 4)

        # 2. Top scanner lid
        has_top_lid = (
            float(np.median(row_p50[: max(1, int(sh * 0.05))])) < paper_surf - 18.0
            and float(row_ink[: max(1, int(sh * 0.04))].max()) < 0.015
        )
        if has_top_lid:
            y = 0
            while y < int(sh * 0.25):
                right_p70 = float(np.percentile(gray[y, int(sw * 0.30) :], 70))
                if row_ink[y] < 0.008 and (
                    row_p50[y] < paper_surf - 14.0 or right_p70 < paper_surf - 16.0
                ):
                    y += 1
                else:
                    break
            if y > int(sh * 0.02):
                y_top = max(0, y - 2)

        # 3. Right scanner lid (measured strictly inside [y_top..y_bot])
        sub_gray = gray[y_top:y_bot, :]
        sub_ink = ink[y_top:y_bot, :]
        sub_col_p60 = np.percentile(sub_gray, 60, axis=0)
        sub_col_ink = sub_ink.mean(axis=0)
        has_right_lid = (
            float(np.median(sub_col_p60[int(sw * 0.95) :])) < paper_surf - 22.0
            and float(sub_col_ink[int(sw * 0.95) :].max()) < 0.015
        )
        if has_right_lid:
            x = sw - 1
            while x > int(sw * 0.55):
                if sub_col_ink[x] < 0.008 and sub_col_p60[x] < paper_surf - 16.0:
                    x -= 1
                else:
                    break
            if x < sw - int(sw * 0.02):
                x_right = min(sw, x + 3)

        # 4. Left scanner lid (in case a folder was scanned from the opposite side)
        has_left_lid = (
            float(np.median(sub_col_p60[: max(1, int(sw * 0.04))])) < paper_surf - 22.0
            and float(sub_col_ink[: max(1, int(sw * 0.04))].max()) < 0.015
        )
        if has_left_lid:
            x = 0
            while x < int(sw * 0.35):
                if sub_col_ink[x] < 0.008 and sub_col_p60[x] < paper_surf - 16.0:
                    x += 1
                else:
                    break
            if x > int(sw * 0.02):
                x_left = max(0, x - 2)

        has_lid = bool(has_top_lid or has_bot_lid or has_left_lid or has_right_lid)

        # 5. Bound-folder vertical spine detector (strictly gated on has_lid to avoid false cuts on single pages)
        spine_x_small: int | None = None
        if (
            remove_spine
            and has_lid
            and (y_bot - y_top) > sh * 0.45
            and (x_right - x_left) > sw * 0.55
        ):
            sheet_gray = gray[y_top:y_bot, x_left:x_right].astype(np.float32)
            sheet_ink = ink[y_top:y_bot, x_left:x_right]
            sheet_sat = hsv[y_top:y_bot, x_left:x_right, 1].astype(np.float32)
            sh_s, sw_s = sheet_gray.shape

            # Mild 3px horizontal smoothing handles slightly slanted spines (1-2°)
            col_p70 = cv2.blur(np.percentile(sheet_gray, 70, axis=0).reshape(1, -1).astype(np.float32), (3, 1)).ravel()
            col_p50 = cv2.blur(np.percentile(sheet_gray, 50, axis=0).reshape(1, -1).astype(np.float32), (3, 1)).ravel()
            col_p70_top = np.percentile(sheet_gray[: sh_s // 2, :], 70, axis=0).astype(np.float32)
            col_p70_bot = np.percentile(sheet_gray[sh_s // 2 :, :], 70, axis=0).astype(np.float32)
            col_p50_top = np.percentile(sheet_gray[: sh_s // 2, :], 50, axis=0).astype(np.float32)
            col_p50_bot = np.percentile(sheet_gray[sh_s // 2 :, :], 50, axis=0).astype(np.float32)
            col_sat_p50 = np.percentile(sheet_sat, 50, axis=0).astype(np.float32)
            col_ink_mean = sheet_ink.mean(axis=0)

            win = max(31, int(sw * 0.08) | 1)

            def _valley(arr: np.ndarray) -> np.ndarray:
                base = cv2.blur(arr.reshape(1, -1), (win, 1)).ravel()
                return np.maximum(0.0, base - arr)

            val_p70 = _valley(col_p70)
            val_p70_top = _valley(col_p70_top)
            val_p70_bot = _valley(col_p70_bot)
            val_p50_top = _valley(col_p50_top)
            val_p50_bot = _valley(col_p50_bot)

            min_val_p70 = np.minimum(val_p70_top, val_p70_bot)
            min_val_p50 = np.minimum(val_p50_top, val_p50_bot)

            x_lo = max(12, int(sw_s * 0.07))
            x_hi = min(int(sw_s * 0.39), int(sw * 0.39))
            best_x: int | None = None
            best_score = 0.0

            for x in range(x_lo, x_hi):
                vp70_min = float(min_val_p70[x])
                vp50_min = float(min_val_p50[x])
                vp_all = float(val_p70[x])

                # Check brown/darker left inside folder cover -> bright white right page
                left_bright = float(np.median(col_p70[max(0, x - 35) : max(1, x - 5)]))
                right_bright = float(np.median(col_p70[min(sw_s - 1, x + 6) : min(sw_s, x + 45)]))
                left_sat = float(np.median(col_sat_p50[max(0, x - 35) : max(1, x - 5)]))
                right_sat = float(np.median(col_sat_p50[min(sw_s - 1, x + 6) : min(sw_s, x + 45)]))
                cover_step = (right_bright - left_bright) > 18.0 and (left_sat - right_sat) > 10.0

                # Check blank white previous-page stub on the left (ignore outer 5% edge shadow)
                in_l = min(max(0, int(sw_s * 0.05)), max(0, x - 12))
                left_slice = col_ink_mean[in_l : max(in_l + 1, x - 6)]
                right_slice = col_ink_mean[min(sw_s - 1, x + 8) : min(sw_s, x + int(sw_s * 0.55))]
                left_ink_avg = float(left_slice.mean()) if left_slice.size else 1.0
                left_ink_p95 = float(np.percentile(left_slice, 95)) if left_slice.size else 1.0
                right_ink_avg = float(right_slice.mean()) if right_slice.size else 0.0
                blank_stub = (
                    left_ink_avg < 0.0035
                    and left_ink_p95 < 0.012
                    and right_ink_avg > max(0.012, left_ink_avg * 6.0)
                )

                # Soft vertical crease dip inside the lower or upper half for blank white stubs
                col_p50_val = float(col_p50[x])
                soft_stub_crease = blank_stub and (
                    vp50_min >= 2.0
                    or (right_bright - col_p50_val) >= 4.0
                    or float(val_p50_bot[x]) >= 6.0
                )

                is_crease = (
                    vp70_min >= 5.5
                    or vp50_min >= 7.5
                    or (vp_all >= 5.0 and cover_step)
                    or soft_stub_crease
                )
                if not is_crease:
                    continue

                # Verify vertical continuity near both top & bottom edges (rejects partial table borders)
                top12 = float(np.percentile(sheet_gray[: max(5, int(sh_s * 0.14)), max(0, x - 4) : min(sw_s, x + 5)], 55))
                bot12 = float(np.percentile(sheet_gray[int(sh_s * 0.86) :, max(0, x - 4) : min(sw_s, x + 5)], 55))
                right_ref = float(np.percentile(sheet_gray[:, min(sw_s - 1, x + 12) : min(sw_s, x + 60)], 75))
                continuous = (right_ref - top12 > 5.0) or (right_ref - bot12 > 5.0) or cover_step or soft_stub_crease
                if not continuous:
                    continue

                # Prefer deeper full-height crease & stronger left-stub evidence
                score = vp70_min * 1.5 + vp50_min * 0.7 + vp_all
                if cover_step:
                    score += 24.0
                if blank_stub:
                    score += 14.0
                if score > best_score:
                    best_score = score
                    best_x = x

            if best_x is not None and (sw_s - best_x) >= int(sw_s * 0.52):
                # Advance past dark shadow crease onto clean right page surface
                sx = best_x
                while sx < min(sw_s - 10, best_x + 18) and col_p70[sx] < paper_surf - 14.0:
                    sx += 1
                spine_x_small = x_left + sx
                x_left = x_left + sx

        # Map back to original image pixels with strict safety bounds
        ox1 = max(0, int(round(x_left / scale)))
        oy1 = max(0, int(round(y_top / scale)))
        ox2 = min(orig_w, int(round(x_right / scale)))
        oy2 = min(orig_h, int(round(y_bot / scale)))
        bw = max(1, ox2 - ox1)
        bh = max(1, oy2 - oy1)

        if bw < orig_w * 0.45 or bh < orig_h * 0.40:
            return SheetDetection((0, 0, orig_w, orig_h), None, (has_top_lid, has_bot_lid, has_left_lid, has_right_lid), has_lid)

        spine_orig = int(round(spine_x_small / scale)) if spine_x_small is not None else None
        return SheetDetection(
            box_px=(ox1, oy1, bw, bh),
            spine_x=spine_orig,
            lid_sides=(has_top_lid, has_bot_lid, has_left_lid, has_right_lid),
            has_lid=has_lid,
        )
