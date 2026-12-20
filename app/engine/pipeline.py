from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from app.config import AppSettings, EngineMode
from app.engine.io_utils import (
    get_image_dpi,
    norm_to_px_box,
    px_to_norm_box,
    read_image,
    rotate_90_cw,
    save_image,
)
from app.engine.opencv_backend import OpenCVArchivalBackend
from app.engine.orientation_ai import OrientationAI
from app.engine.scantailor_backend import ScanTailorBackend
from app.engine.sheet_detector import FlatbedSheetDetector
from app.models import DocStatus, DocumentRecord

logger = logging.getLogger(__name__)


@dataclass
class PreviewResult:
    aligned_bgr: np.ndarray  # After 90-deg rotation + fine deskew (input for interactive crop box)
    output_bgr: np.ndarray  # Final cropped + color-processed output preview
    crop_box_norm: tuple[float, float, float, float]
    record: DocumentRecord
    engine_label: str


class DocumentPipeline:
    """Unified archival document processing pipeline: AI Orientation -> Deskew -> Crop -> Color."""

    def __init__(self) -> None:
        self.orientation_ai = OrientationAI.shared()
        self.scantailor = ScanTailorBackend()
        self.opencv = OpenCVArchivalBackend()
        self.sheet_detector = FlatbedSheetDetector()

    def get_engine_status(self, settings: AppSettings) -> tuple[str, bool]:
        """Return (human-readable status text, scantailor_ready)."""
        st_ok, st_msg, _ = self.scantailor.check_availability(settings.scantailor_cli_path)
        ai_ok = self.orientation_ai.available
        if settings.engine_mode == EngineMode.OPENCV:
            ai_part = "ИИ готов" if ai_ok else "ИИ отключён"
            return f"OpenCV + {ai_part}", False
        if st_ok:
            ai_part = " + ИИ" if ai_ok else ""
            return f"ScanTailor CLI{ai_part} готов", True
        if settings.engine_mode == EngineMode.SCANTAILOR:
            return st_msg, False
        ai_part = "ИИ готов" if ai_ok else "без ИИ"
        return f"OpenCV ({ai_part}) • ScanTailor недоступен", False

    def _should_use_scantailor(self, settings: AppSettings) -> bool:
        if settings.engine_mode == EngineMode.OPENCV:
            return False
        st_ok, _, _ = self.scantailor.check_availability(settings.scantailor_cli_path)
        return st_ok

    def process_file(
        self,
        record: DocumentRecord,
        settings: AppSettings,
        save_output: bool = True,
        force_preview_fast: bool = False,
        cached_source_bgr: np.ndarray | None = None,
    ) -> PreviewResult:
        """Process a single document record according to settings and manual overrides."""
        t0 = time.perf_counter()
        review_reasons: list[str] = []

        src_bgr = cached_source_bgr if cached_source_bgr is not None else read_image(record.input_path)
        if src_bgr is None:
            record.status = DocStatus.ERROR
            record.error_message = "Не удалось открыть файл изображения"
            record.processing_ms = (time.perf_counter() - t0) * 1000.0
            raise RuntimeError(record.error_message)

        dpi = get_image_dpi(record.input_path, src_bgr.shape)
        record.source_dpi = dpi

        # Stage 0: Isolate target physical sheet from raw flatbed folder scan
        # (removes open-lid scanner strips and left bound-folder spine/stub when present).
        # Bypassed if user explicitly requested "Вся страница" (disable_crop).
        crop_disabled = record.overrides.disable_crop or not settings.enable_crop
        if settings.enable_sheet_extract and not record.overrides.disable_crop:
            sheet_det = self.sheet_detector.detect(
                src_bgr,
                remove_spine=settings.remove_folder_spine,
            )
            sx, sy, sw, sh = sheet_det.box_px
            sheet_bgr = src_bgr[sy : sy + sh, sx : sx + sw]
        else:
            sheet_bgr = src_bgr

        # Stage 1: Orientation (0/90/180/270) on the isolated target sheet
        if record.overrides.rotation_90 is not None:
            rot_cw = int(record.overrides.rotation_90) % 360
        elif settings.enable_ai_orientation and self.orientation_ai.available:
            pred = self.orientation_ai.predict(sheet_bgr)
            record.detected_rotation_90 = pred.fix_cw
            record.orientation_confidence = pred.confidence
            if pred.confidence < settings.ai_confidence_threshold:
                # Avoid risky blind flips when the classifier is uncertain — keep 0° and flag!
                if pred.fix_cw != 0:
                    rot_cw = 0
                    review_reasons.append(
                        f"Неуверенная ориентация ИИ ({pred.fix_cw}°, уверенность {pred.confidence*100:.0f}%) — проверьте поворот"
                    )
                else:
                    rot_cw = 0
                    review_reasons.append(
                        f"Низкая уверенность ориентации ИИ ({pred.confidence*100:.0f}%) — проверьте поворот"
                    )
            else:
                rot_cw = pred.fix_cw
        else:
            record.detected_rotation_90 = 0
            record.orientation_confidence = 0.0
            rot_cw = 0

        upright_bgr = rotate_90_cw(sheet_bgr, rot_cw)

        # Stage 2: OpenCV analysis (always run for fast interactive crop box & deskew metadata)
        effective_color = record.overrides.color_mode or settings.color_mode
        border_mode = "paper" if effective_color.value == "natural" else "white"

        if record.overrides.deskew_angle is not None:
            skew_angle = float(record.overrides.deskew_angle)
        elif settings.enable_deskew:
            det_angle, skew_conf = self.opencv.detect_skew_angle(upright_bgr)
            record.detected_skew_angle = det_angle
            record.skew_confidence = skew_conf
            skew_angle = det_angle
            if abs(det_angle) >= 6.5 and skew_conf < 0.45:
                review_reasons.append(
                    f"Большой угол наклона ({det_angle:+.1f}°) при низкой уверенности — проверьте"
                )
        else:
            record.detected_skew_angle = 0.0
            record.skew_confidence = 1.0
            skew_angle = 0.0

        aligned_bgr = self.opencv.rotate_deskew(upright_bgr, skew_angle, border_mode=border_mode)
        ah, aw = aligned_bgr.shape[:2]

        # Stage 3: Content box detection / manual override
        if crop_disabled:
            crop_px = (0, 0, aw, ah)
            crop_norm = (0.0, 0.0, 1.0, 1.0)
        elif record.overrides.crop_box_norm is not None:
            crop_norm = record.overrides.crop_box_norm
            crop_px = norm_to_px_box(crop_norm, aw, ah)
        else:
            crop_px, crop_warnings = self.opencv.detect_content_box(
                aligned_bgr,
                sensitivity=settings.sensitivity,
                margins_mm=settings.margins_mm,
                dpi=dpi,
            )
            crop_norm = px_to_norm_box(crop_px, aw, ah)
            review_reasons.extend(crop_warnings)

        record.crop_box_norm = crop_norm

        # Stage 4: Final render via ScanTailor CLI (when active & not live-slider preview) or OpenCV
        use_st = (not force_preview_fast) and self._should_use_scantailor(settings)
        engine_label = "OpenCV + ИИ" if self.orientation_ai.available else "OpenCV"
        output_bgr: np.ndarray | None = None

        if use_st:
            try:
                st_manual_angle = float(record.overrides.deskew_angle) if record.overrides.deskew_angle is not None else None
                st_manual_crop = None
                if record.overrides.crop_box_norm is not None:
                    # Convert normalized box from OpenCV aligned space onto upright space for ScanTailor
                    uh, uw = upright_bgr.shape[:2]
                    st_manual_crop = norm_to_px_box(record.overrides.crop_box_norm, uw, uh)
                output_bgr, meta = self.scantailor.process_image(
                    upright_bgr,
                    dpi=dpi,
                    settings=settings,
                    manual_angle=st_manual_angle,
                    manual_crop_px=st_manual_crop,
                    color_mode_override=record.overrides.color_mode,
                    disable_crop=crop_disabled,
                )
                engine_label = meta.get("engine", "ScanTailor CLI")
            except Exception as exc:
                logger.warning("ScanTailor fallback to OpenCV for %s: %s", record.input_path, exc)
                review_reasons.append("ScanTailor не справился с кадром — применён резервный OpenCV")
                output_bgr = None

        if output_bgr is None:
            cx, cy, cw, ch = crop_px
            cropped = aligned_bgr[cy : cy + ch, cx : cx + cw]
            output_bgr = self.opencv.apply_color_mode(cropped, effective_color)

        record.engine_used = engine_label
        record.review_reasons = review_reasons
        record.error_message = ""

        # Preserve explicit APPROVED status when user manually saved/approved
        if not force_preview_fast:
            if record.overrides.has_any() and save_output:
                record.status = DocStatus.APPROVED if record.status == DocStatus.APPROVED else (
                    DocStatus.NEEDS_REVIEW if review_reasons else DocStatus.OK
                )
            elif review_reasons:
                record.status = DocStatus.NEEDS_REVIEW
            else:
                record.status = DocStatus.OK

        if save_output and record.output_path:
            ok = save_image(
                record.output_path,
                output_bgr,
                fmt=settings.output_format,
                jpeg_quality=settings.jpeg_quality,
                dpi=dpi,
            )
            if not ok:
                record.status = DocStatus.ERROR
                record.error_message = f"Не удалось сохранить файл: {record.output_path}"
                record.processing_ms = (time.perf_counter() - t0) * 1000.0
                raise RuntimeError(record.error_message)

        record.processing_ms = (time.perf_counter() - t0) * 1000.0
        return PreviewResult(
            aligned_bgr=aligned_bgr,
            output_bgr=output_bgr,
            crop_box_norm=crop_norm,
            record=record,
            engine_label=engine_label,
        )
