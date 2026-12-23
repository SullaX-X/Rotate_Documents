from __future__ import annotations

import math

import cv2
import numpy as np

from app.config import ColorMode, ContentSensitivity


class OpenCVArchivalBackend:
    """High-accuracy archival document deskew, content-box cropping, and background cleanup."""

    @staticmethod
    def _downscale_max(img: np.ndarray, max_dim: int = 1200) -> tuple[np.ndarray, float]:
        h, w = img.shape[:2]
        long_side = max(h, w)
        if long_side <= max_dim:
            return img, 1.0
        scale = max_dim / float(long_side)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, scale

    @staticmethod
    def _estimate_paper_color(img_bgr: np.ndarray) -> tuple[int, int, int]:
        """Estimate background paper color from robust upper-percentile perimeter pixels."""
        h, w = img_bgr.shape[:2]
        strip = max(4, min(20, min(h, w) // 30))
        top = img_bgr[:strip, :, :].reshape(-1, 3)
        bottom = img_bgr[h - strip :, :, :].reshape(-1, 3)
        left = img_bgr[:, :strip, :].reshape(-1, 3)
        right = img_bgr[:, w - strip :, :].reshape(-1, 3)
        border = np.vstack([top, bottom, left, right])
        # Use 65th percentile per channel to ignore occasional dark scanner edge shadows
        lum = border.mean(axis=1)
        bright_mask = lum >= np.percentile(lum, 50)
        sample = border[bright_mask] if bright_mask.any() else border
        med = np.median(sample, axis=0)
        return (int(med[0]), int(med[1]), int(med[2]))

    @staticmethod
    def _estimate_illumination_bg(gray: np.ndarray, max_work: int = 512) -> np.ndarray:
        """Fast smooth illumination background estimate using morphological closing + Gaussian blur."""
        h, w = gray.shape[:2]
        scale = min(1.0, max_work / float(max(h, w)))
        small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
        k = max(15, int(min(small.shape[:2]) * 0.065) | 1)
        k = min(k, 51)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
        blur_k = max(11, (k // 2) | 1)
        smooth = cv2.GaussianBlur(closed, (blur_k, blur_k), 0)
        if scale < 1.0:
            return cv2.resize(smooth, (w, h), interpolation=cv2.INTER_LINEAR)
        return smooth

    @classmethod
    def _detect_dark_border_margins(cls, gray: np.ndarray) -> tuple[int, int, int, int]:
        """Detect solid dark scanner border strips touching image edges (top, bottom, left, right)."""
        h, w = gray.shape[:2]
        max_band_y = max(4, int(h * 0.08))
        max_band_x = max(4, int(w * 0.08))

        # Estimate inner paper brightness (ignore outer 10% rim)
        cy0, cy1 = int(h * 0.12), int(h * 0.88)
        cx0, cx1 = int(w * 0.12), int(w * 0.88)
        if cy1 <= cy0 or cx1 <= cx0:
            return 0, 0, 0, 0
        inner = gray[cy0:cy1, cx0:cx1]
        paper_lum = float(np.percentile(inner, 78))
        dark_thresh = max(45.0, min(165.0, paper_lum * 0.58))

        # Also handle pages with a very dark outer scanner mat surrounding a white page
        # (e.g., dark top scanner band or left/right border shadows).
        def scan_rows(start: int, stop: int, step: int) -> int:
            count = 0
            for y in range(start, stop, step):
                row = gray[y, cx0:cx1]
                dark_frac = float(np.mean(row < dark_thresh))
                if dark_frac > 0.58:
                    count += 1
                elif count > 0 and float(np.mean(row < dark_thresh + 20.0)) > 0.72:
                    count += 1
                else:
                    break
            return count

        def scan_cols(start: int, stop: int, step: int) -> int:
            count = 0
            for x in range(start, stop, step):
                col = gray[cy0:cy1, x]
                dark_frac = float(np.mean(col < dark_thresh))
                if dark_frac > 0.58:
                    count += 1
                elif count > 0 and float(np.mean(col < dark_thresh + 20.0)) > 0.72:
                    count += 1
                else:
                    break
            return count

        top = scan_rows(0, max_band_y, 1)
        bottom = scan_rows(h - 1, h - 1 - max_band_y, -1)
        left = scan_cols(0, max_band_x, 1)
        right = scan_cols(w - 1, w - 1 - max_band_x, -1)
        return top, bottom, left, right

    @classmethod
    def _build_deskew_binary(cls, img_bgr: np.ndarray) -> np.ndarray:
        """Create a clean binary map emphasizing horizontal text lines for projection deskew."""
        small, _ = cls._downscale_max(img_bgr, max_dim=900)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]

        # Background subtraction handles yellowed paper and uneven scanner lighting
        bg = cls._estimate_illumination_bg(gray, max_work=384)
        diff = cv2.subtract(bg, gray)
        norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)

        # Combine with adaptive threshold for faint strokes
        _, bw_diff = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bw_adapt = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 11
        )
        binary = cv2.bitwise_and(bw_diff, bw_adapt)

        # Strip outer 4% border + detected dark scanner edges to avoid skewing on scanner rim
        bt, bb, bl, br = cls._detect_dark_border_margins(gray)
        pad_y = max(bt + 4, int(h * 0.04))
        pad_b = max(bb + 4, int(h * 0.04))
        pad_x = max(bl + 4, int(w * 0.04))
        pad_r = max(br + 4, int(w * 0.04))

        mask = np.zeros_like(binary)
        if pad_y < h - pad_b and pad_x < w - pad_r:
            mask[pad_y : h - pad_b, pad_x : w - pad_r] = binary[pad_y : h - pad_b, pad_x : w - pad_r]
        else:
            mask = binary

        # Remove single-pixel noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

        # Shrink slightly further for fast projection sweeps
        work, _ = cls._downscale_max(mask, max_dim=560)
        return work

    @classmethod
    def detect_skew_angle(cls, img_bgr: np.ndarray) -> tuple[float, float]:
        """Detect small document skew angle using coarse-to-fine horizontal projection variance.

        Returns (angle_deg_ccw_to_fix, confidence_0_to_1).
        Positive angle rotates image counter-clockwise (cv2.getRotationMatrix2D convention).
        """
        binary = cls._build_deskew_binary(img_bgr)
        h, w = binary.shape[:2]
        if int(cv2.countNonZero(binary)) < max(120, int(h * w * 0.002)):
            return 0.0, 0.0

        # Emphasize horizontal edge transitions using vertical derivative energy? No —
        # for text lines, row-sum squared gradient sum((proj[i+1]-proj[i])^2) peaks sharply
        # when text baselines & table rules are perfectly horizontal.
        bin_f = (binary > 0).astype(np.float32)
        center = (w * 0.5, h * 0.5)

        def score_angle(angle: float) -> float:
            if abs(angle) < 1e-4:
                rot = bin_f
            else:
                mat = cv2.getRotationMatrix2D(center, angle, 1.0)
                rot = cv2.warpAffine(
                    bin_f,
                    mat,
                    (w, h),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )
            proj = rot.sum(axis=1)
            diff = np.diff(proj)
            return float(np.dot(diff, diff))

        # Coarse sweep: -12..+12 deg step 0.5 deg (covers real archival scans safely)
        coarse_angles = np.arange(-12.0, 12.01, 0.5)
        coarse_scores = np.array([score_angle(float(a)) for a in coarse_angles], dtype=np.float64)
        best_idx = int(np.argmax(coarse_scores))
        best_coarse = float(coarse_angles[best_idx])

        # Fine sweep around best coarse peak
        fine_angles = np.arange(best_coarse - 0.8, best_coarse + 0.81, 0.1)
        fine_scores = np.array([score_angle(float(a)) for a in fine_angles], dtype=np.float64)
        best_fine_idx = int(np.argmax(fine_scores))
        best_angle = float(round(fine_angles[best_fine_idx], 1))
        best_score = float(fine_scores[best_fine_idx])

        median_score = float(np.median(coarse_scores)) + 1e-9
        ratio = best_score / median_score

        # Confidence scaled from peak-to-median sharpness ratio
        confidence = max(0.0, min(1.0, (ratio - 1.15) / 1.85))

        # Guard against spurious rotations on blank pages, pure round stamps, or noisy paper
        if ratio < 1.25:
            return 0.0, round(confidence, 3)

        # Tiny sub-0.15 deg tilt doesn't justify resampling
        if abs(best_angle) < 0.15:
            return 0.0, round(max(confidence, 0.8), 3)

        # On very wide narrow strips, cap extreme accidental skew
        aspect = w / float(max(1, h))
        if aspect > 3.2 and abs(best_angle) > 8.0 and confidence < 0.55:
            return 0.0, round(confidence, 3)

        return best_angle, round(confidence, 3)

    @classmethod
    def rotate_deskew(
        cls,
        img_bgr: np.ndarray,
        angle_deg: float,
        border_mode: str = "paper",
    ) -> np.ndarray:
        """Rotate image by angle_deg (CCW positive) expanding canvas with clean background fill."""
        if abs(angle_deg) < 0.05:
            return img_bgr.copy()

        h, w = img_bgr.shape[:2]
        center = (w / 2.0, h / 2.0)
        mat = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
        cos = abs(mat[0, 0])
        sin = abs(mat[0, 1])
        new_w = max(w, int(math.ceil(h * sin + w * cos)))
        new_h = max(h, int(math.ceil(h * cos + w * sin)))
        mat[0, 2] += (new_w / 2.0) - center[0]
        mat[1, 2] += (new_h / 2.0) - center[1]

        border_color = (255, 255, 255) if border_mode == "white" else cls._estimate_paper_color(img_bgr)
        return cv2.warpAffine(
            img_bgr,
            mat,
            (new_w, new_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_color,
        )

    @classmethod
    def detect_content_box(
        cls,
        img_bgr: np.ndarray,
        sensitivity: ContentSensitivity = ContentSensitivity.NORMAL,
        margins_mm: float = 5.0,
        dpi: int = 150,
    ) -> tuple[tuple[int, int, int, int], list[str]]:
        """Detect smart archival content box preserving faint ink, stamps, and handwriting."""
        warnings: list[str] = []
        orig_h, orig_w = img_bgr.shape[:2]
        small, scale = cls._downscale_max(img_bgr, max_dim=1100)
        sh, sw = small.shape[:2]

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]

        # Sensitivity tuning
        if sensitivity == ContentSensitivity.CAUTIOUS:
            diff_floor, sat_delta, min_area, open_k, edge_guard_mult = 14.0, 20.0, 28, 2, 1.0
            extra_pad_px = 14
        elif sensitivity == ContentSensitivity.AGGRESSIVE:
            diff_floor, sat_delta, min_area, open_k, edge_guard_mult = 26.0, 34.0, 95, 3, 1.3
            extra_pad_px = 2
        else:
            diff_floor, sat_delta, min_area, open_k, edge_guard_mult = 19.0, 26.0, 50, 2, 1.15
            extra_pad_px = 6

        # 1. Exclude solid dark scanner bands touching edges
        bt, bb, bl, br = cls._detect_dark_border_margins(gray)
        valid_top = bt + (2 if bt > 0 else 0)
        valid_bot = sh - bb - (2 if bb > 0 else 0)
        valid_left = bl + (2 if bl > 0 else 0)
        valid_right = sw - br - (2 if br > 0 else 0)

        # 2. Local background-subtracted darkness mask (catches faint dot-matrix & yellowed paper)
        bg = cls._estimate_illumination_bg(gray, max_work=420)
        dark_diff = cv2.subtract(bg, gray).astype(np.float32)

        # Adaptive noise floor based on interior background roughness
        roi = dark_diff[valid_top:valid_bot, valid_left:valid_right]
        if roi.size > 0:
            noise_est = float(np.percentile(roi, 70))
            dark_thresh = max(diff_floor, noise_est + diff_floor * 0.85)
        else:
            dark_thresh = diff_floor
        # Require genuine local sharpness so smooth scanner-lid glare gradients never trigger
        blur_s = cv2.GaussianBlur(gray, (5, 5), 0)
        hp = cv2.subtract(blur_s, gray)
        mask_dark = ((dark_diff >= dark_thresh) & (hp >= 4)).astype(np.uint8) * 255

        # 3. Color saturation boost mask (preserves faint blue/purple stamps, signatures, tape/marks)
        sat_roi = sat[valid_top:valid_bot, valid_left:valid_right]
        sat_med = float(np.median(sat_roi)) if sat_roi.size > 0 else 10.0
        sat_thresh = min(140.0, sat_med + sat_delta)
        mask_sat = ((sat >= sat_thresh) & (gray < 245)).astype(np.uint8) * 255

        # 4. Crisp edge mask (catches bright-on-dark borders or faint printed boxes)
        grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        mask_edge = (grad >= (dark_thresh + 10.0)).astype(np.uint8) * 255

        fg = cv2.bitwise_or(mask_dark, mask_sat)
        fg = cv2.bitwise_or(fg, mask_edge)

        # Zero out detected dark scanner edge strips
        border_mask = np.zeros_like(fg)
        if valid_top < valid_bot and valid_left < valid_right:
            border_mask[valid_top:valid_bot, valid_left:valid_right] = fg[valid_top:valid_bot, valid_left:valid_right]
            fg = border_mask

        # Clean dust speckles and isolated tiny scanner-glass specks before dilation
        fg = cv2.morphologyEx(
            fg,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (open_k, open_k)),
        )
        # Drop isolated tiny noise components (< 0.018% of working image)
        n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        min_blob_px = max(6, int(sw * sh * 0.00018))
        if sensitivity == ContentSensitivity.CAUTIOUS:
            min_blob_px = max(4, int(min_blob_px * 0.5))
        elif sensitivity == ContentSensitivity.AGGRESSIVE:
            min_blob_px = max(10, int(min_blob_px * 1.6))
        if n_cc > 1:
            keep = np.zeros(n_cc, dtype=np.uint8)
            for lbl in range(1, n_cc):
                if cc_stats[lbl, cv2.CC_STAT_AREA] >= min_blob_px:
                    keep[lbl] = 255
            fg = keep[cc_labels]

        # Connect nearby text/lines into content regions
        connect_w = max(9, int(sw * 0.018))
        connect_h = max(7, int(sh * 0.012))
        connected = cv2.dilate(
            fg,
            cv2.getStructuringElement(cv2.MORPH_RECT, (connect_w, connect_h)),
            iterations=1,
        )

        contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_x, min_y = sw, sh
        max_x, max_y = 0, 0
        found = False
        edge_tol = max(4, int(min(sw, sh) * 0.012 * edge_guard_mult))

        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            # Reject extreme thin edge-hugging scanner artifacts/shadows
            is_thin_vert = bw < max(10, int(sw * 0.025)) and bh > int(sh * 0.30)
            is_thin_horiz = bh < max(10, int(sh * 0.025)) and bw > int(sw * 0.30)
            touches_edge = (
                bx <= valid_left + edge_tol
                or by <= valid_top + edge_tol
                or (bx + bw) >= valid_right - edge_tol
                or (by + bh) >= valid_bot - edge_tol
            )
            if touches_edge and (is_thin_vert or is_thin_horiz):
                # Only skip if it contains almost no interior ink density
                patch = mask_dark[by : by + bh, bx : bx + bw]
                if patch.size > 0 and float(np.mean(patch > 0)) > 0.72:
                    continue

            # Reject huge full-frame contour covering > 98% if it's purely scanner border
            if area > sw * sh * 0.985 and (bt > 0 or bb > 0 or bl > 0 or br > 0):
                continue

            min_x = min(min_x, bx)
            min_y = min(min_y, by)
            max_x = max(max_x, bx + bw)
            max_y = max(max_y, by + bh)
            found = True

        if not found or max_x <= min_x or max_y <= min_y:
            warnings.append("Не удалось уверенно выделить область контента — оставлена вся страница")
            return (0, 0, orig_w, orig_h), warnings

        # Convert box back to original pixel coords
        ox1 = int(round(min_x / scale))
        oy1 = int(round(min_y / scale))
        ox2 = int(round(max_x / scale))
        oy2 = int(round(max_y / scale))

        # Apply user margin (mm -> px via DPI) plus small safety buffer,
        # while clamping against detected dark scanner border strips.
        mm_to_px = max(0.0, float(margins_mm)) * (max(72, int(dpi)) / 25.4)
        pad_px = int(round(mm_to_px + extra_pad_px))
        min_safe_left = int(round(bl / scale)) if bl > 2 else 0
        min_safe_top = int(round(bt / scale)) if bt > 2 else 0
        max_safe_right = orig_w - (int(round(br / scale)) if br > 2 else 0)
        max_safe_bottom = orig_h - (int(round(bb / scale)) if bb > 2 else 0)
        ox1 = max(min_safe_left, ox1 - pad_px)
        oy1 = max(min_safe_top, oy1 - pad_px)
        ox2 = min(max_safe_right, ox2 + pad_px)
        oy2 = min(max_safe_bottom, oy2 + pad_px)

        bw_out = max(1, ox2 - ox1)
        bh_out = max(1, oy2 - oy1)
        area_ratio = (bw_out * bh_out) / float(max(1, orig_w * orig_h))

        # Sanity check for suspiciously tiny crop (e.g., blank or super-faint scan)
        if area_ratio < 0.16:
            warnings.append(f"Слишком маленькая область контента ({area_ratio*100:.0f}%) — проверьте рамку")
            # Keep safer wider box instead of destroying the page
            return (0, 0, orig_w, orig_h), warnings

        return (ox1, oy1, bw_out, bh_out), warnings

    @classmethod
    def apply_color_mode(cls, img_bgr: np.ndarray, color_mode: ColorMode) -> np.ndarray:
        """Apply archival color processing mode."""
        if color_mode == ColorMode.NATURAL:
            return img_bgr

        if color_mode == ColorMode.CLEAN_PRINT:
            # LAB illumination normalization: whitens yellowed/shadowed paper while keeping stamps colorful!
            lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            bg = cls._estimate_illumination_bg(l_chan, max_work=480)
            bg_safe = np.maximum(bg, 40).astype(np.float32)
            l_norm = np.clip((l_chan.astype(np.float32) / bg_safe) * 248.0, 0, 255).astype(np.uint8)
            # Gentle white-point lift to clear residual off-white paper tint
            white_pt = float(np.percentile(l_norm, 92))
            if white_pt > 180:
                l_norm = np.clip((l_norm.astype(np.float32) / white_pt) * 255.0, 0, 255).astype(np.uint8)
            # Mild contrast curve on dark ink strokes
            lut = np.array(
                [min(255, max(0, int(((i / 255.0) ** 1.18) * 255))) for i in range(256)],
                dtype=np.uint8,
            )
            l_out = cv2.LUT(l_norm, lut)
            merged = cv2.merge([l_out, a_chan, b_chan])
            out_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
            # Softly neutralize very bright paper pixels (including faint yellowed tint)
            # while preserving blue/purple stamps, signatures, and colored markings.
            hsv = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2HSV)
            # Low-saturation light paper OR slightly warmer yellowed paper (hue ~10..38)
            is_bright = hsv[:, :, 2] > 224
            is_neutral = hsv[:, :, 1] < 44
            is_yellow_paper = (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] < 72) & (hsv[:, :, 2] > 218)
            paper_mask = is_bright & (is_neutral | is_yellow_paper)
            out_bgr[paper_mask] = (255, 255, 255)
            return out_bgr

        # ColorMode.BW: illumination-normalized crisp black & white with despeckle
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        bg = cls._estimate_illumination_bg(gray, max_work=480)
        bg_safe = np.maximum(bg, 40).astype(np.float32)
        norm = np.clip((gray.astype(np.float32) / bg_safe) * 255.0, 0, 255).astype(np.uint8)
        bw = cv2.adaptiveThreshold(
            norm,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            14,
        )
        # Remove isolated tiny dark speckles on white paper
        inv = 255 - bw
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
        clean_inv = np.zeros_like(inv)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= 3:
                clean_inv[labels == lbl] = 255
        clean_bw = 255 - clean_inv
        return cv2.cvtColor(clean_bw, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def apply_contrast(img_bgr: np.ndarray, contrast_pct: int | float) -> np.ndarray:
        """Adjust image contrast on LAB lightness channel around midpoint 128.

        Args:
            img_bgr: Source BGR image.
            contrast_pct: Percentage in [-50, +100]. 0 keeps the image unchanged.
        """
        pct = max(-50.0, min(100.0, float(contrast_pct)))
        if abs(pct) < 1.0:
            return img_bgr
        alpha = 1.0 + (pct / 100.0)
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_adj = np.clip((l_chan.astype(np.float32) - 128.0) * alpha + 128.0, 0.0, 255.0).astype(np.uint8)
        merged = cv2.merge([l_adj, a_chan, b_chan])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
