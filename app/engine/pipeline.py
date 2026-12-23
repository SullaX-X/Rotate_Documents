from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from app.config import AppSettings, EngineMode
from app.engine.docaligner_ai import (
    DocAlignerAI,
    detect_document_quad,
    full_page_quad_norm,
    is_full_page_quad,
    quad_norm_to_px,
    quad_px_to_norm,
    warp_perspective_quad,
)
from app.engine.io_utils import (
    get_image_dpi,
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
    source_bgr: np.ndarray  # Original image shown in the 4-corner trapezoid editor
    aligned_bgr: np.ndarray  # Alias for source_bgr (for backward compatibility)
    output_bgr: np.ndarray  # Exact final perspective-warped, oriented & color-processed result
    quad_norm: list[list[float]]  # 4 normalized corner points [[x,y],...] on source_bgr
    record: DocumentRecord
    engine_label: str


class DocumentPipeline:
    """Unified WYSIWYG archival pipeline:
    1. Local 4-corner trapezoid detection (DocAligner FastViT-SA24 + FlatbedSheetDetector)
    2. 4-point perspective warp (flattens trapezoids & skewed pages cleanly)
    3. 3-zone local Orientation AI (0° / 90° / 180° / 270°)
    4. Fine residual deskew + optional color enhancement or ScanTailor CLI
    """

    def __init__(self) -> None:
        self.docaligner_ai = DocAlignerAI.shared()
        self.orientation_ai = OrientationAI.shared()
        self.scantailor = ScanTailorBackend()
        self.opencv = OpenCVArchivalBackend()
        self.sheet_detector = FlatbedSheetDetector()

    def get_engine_status(self, settings: AppSettings) -> tuple[str, bool]:
        """Return (human-readable status text, primary_ai_ready)."""
        da_ok = self.docaligner_ai.available
        ori_ok = self.orientation_ai.available
        st_ok, st_msg, _ = self.scantailor.check_availability(settings.scantailor_cli_path)

        if settings.engine_mode == EngineMode.SCANTAILOR:
            if st_ok:
                ai_part = " + ИИ" if ori_ok else ""
                return f"ScanTailor CLI{ai_part} готов", True
            return st_msg, False

        if settings.engine_mode == EngineMode.OPENCV:
            label = "OpenCV + ИИ ориентации" if ori_ok else "OpenCV (базовый)"
            return label, ori_ok

        if da_ok and ori_ok:
            return "Нейросети готовы (DocAligner + ИИ)", True
        if da_ok:
            return "DocAligner готов (без ИИ ориент.)", True
        if ori_ok:
            return "OpenCV + ИИ (DocAligner не найден)", False
        return "Базовый OpenCV (модели не найдены)", False

    def process_file(
        self,
        record: DocumentRecord,
        settings: AppSettings,
        save_output: bool = True,
        force_preview_fast: bool = False,
        cached_source_bgr: np.ndarray | None = None,
    ) -> PreviewResult:
        """Process a single document record with 100% WYSIWYG preview/output parity."""
        t0 = time.perf_counter()
        review_reasons: list[str] = []

        src_bgr = cached_source_bgr if cached_source_bgr is not None else read_image(record.input_path)
        if src_bgr is None:
            record.status = DocStatus.ERROR
            record.error_message = "Не удалось открыть файл изображения"
            record.processing_ms = (time.perf_counter() - t0) * 1000.0
            raise RuntimeError(record.error_message)

        sh, sw = src_bgr.shape[:2]
        dpi = get_image_dpi(record.input_path, src_bgr.shape)
        record.source_dpi = dpi

        # Stage 1: 4-corner trapezoid detection / manual override on original source image
        crop_disabled = record.overrides.disable_crop or not settings.enable_crop
        quad_source = "full_page"

        if crop_disabled:
            quad_norm = full_page_quad_norm()
            quad_px = quad_norm_to_px(quad_norm, sw, sh)
            record.quad_confidence = 1.0
        elif record.overrides.quad_norm is not None and len(record.overrides.quad_norm) == 4:
            quad_norm = [[float(p[0]), float(p[1])] for p in record.overrides.quad_norm]
            quad_px = quad_norm_to_px(quad_norm, sw, sh)
            quad_source = "manual"
            record.quad_confidence = 1.0
        elif settings.enable_sheet_extract:
            use_da = settings.engine_mode != EngineMode.OPENCV
            qdet = detect_document_quad(
                src_bgr,
                remove_spine=settings.remove_folder_spine,
                use_ai=use_da,
            )
            quad_px = qdet.quad_px
            quad_norm = quad_px_to_norm(quad_px, sw, sh)
            quad_source = qdet.source
            record.quad_confidence = qdet.confidence
        else:
            quad_norm = full_page_quad_norm()
            quad_px = quad_norm_to_px(quad_norm, sw, sh)
            record.quad_confidence = 1.0

        record.quad_norm = quad_norm

        # Stage 2: 4-point perspective warp (flattens trapezoids & skewed pages cleanly)
        if crop_disabled or is_full_page_quad(quad_norm):
            warped_bgr = src_bgr.copy()
        else:
            warped_bgr = warp_perspective_quad(src_bgr, quad_px)

        # Stage 3: 3-zone local Orientation AI (0°/90°/180°/270°) on warped target sheet
        if record.overrides.rotation_90 is not None:
            rot_cw = int(record.overrides.rotation_90) % 360
        elif settings.enable_ai_orientation and self.orientation_ai.available:
            pred = self.orientation_ai.predict(warped_bgr)
            record.detected_rotation_90 = pred.fix_cw
            record.orientation_confidence = pred.confidence
            if pred.confidence < settings.ai_confidence_threshold:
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

        upright_bgr = rotate_90_cw(warped_bgr, rot_cw)

        # Stage 4: Fine residual deskew (only if noticeable tilt remains after perspective warp)
        effective_color = record.overrides.color_mode or settings.color_mode
        effective_contrast = (
            int(record.overrides.contrast)
            if record.overrides.contrast is not None
            else int(settings.contrast)
        )
        border_mode = "paper" if effective_color.value == "natural" else "white"

        if record.overrides.deskew_angle is not None:
            skew_angle = float(record.overrides.deskew_angle)
            record.detected_skew_angle = skew_angle
            straight_bgr = self.opencv.rotate_deskew(upright_bgr, skew_angle, border_mode=border_mode)
        elif settings.enable_deskew:
            det_angle, skew_conf = self.opencv.detect_skew_angle(upright_bgr)
            record.detected_skew_angle = det_angle
            record.skew_confidence = skew_conf
            # Perspective warp already removes most skew; only rotate if clearly tilted
            if abs(det_angle) >= 0.35 and skew_conf >= 0.35:
                straight_bgr = self.opencv.rotate_deskew(upright_bgr, det_angle, border_mode=border_mode)
            else:
                straight_bgr = upright_bgr
        else:
            record.detected_skew_angle = 0.0
            record.skew_confidence = 1.0
            straight_bgr = upright_bgr

        # Stage 5: Optional ScanTailor CLI (when explicitly selected in Advanced Settings) or direct color mode
        output_bgr: np.ndarray | None = None
        if quad_source == "docaligner_ai":
            engine_label = "DocAligner + ИИ"
        elif quad_source == "manual":
            engine_label = "Ручная трапеция"
        elif quad_source == "sheet_detector":
            engine_label = "OpenCV + ИИ"
        else:
            engine_label = "Полная стр."

        if (
            settings.engine_mode == EngineMode.SCANTAILOR
            and not force_preview_fast
            and self.scantailor.check_availability(settings.scantailor_cli_path)[0]
        ):
            try:
                st_manual_angle = float(record.overrides.deskew_angle) if record.overrides.deskew_angle is not None else None
                # Respect already-applied 4-corner perspective warp when manual/DocAligner cropped
                st_disable_crop = bool(crop_disabled or quad_source in ("manual", "docaligner_ai"))
                st_in = upright_bgr
                if effective_color.value == "bw" and abs(effective_contrast) >= 1:
                    st_in = self.opencv.apply_contrast(upright_bgr, effective_contrast)
                output_bgr, meta = self.scantailor.process_image(
                    st_in,
                    dpi=dpi,
                    settings=settings,
                    manual_angle=st_manual_angle,
                    manual_crop_px=None,
                    color_mode_override=record.overrides.color_mode,
                    disable_crop=st_disable_crop,
                )
                if effective_color.value != "bw" and abs(effective_contrast) >= 1:
                    output_bgr = self.opencv.apply_contrast(output_bgr, effective_contrast)
                engine_label = meta.get("engine", "ScanTailor CLI")
            except Exception as exc:
                logger.warning("ScanTailor fallback for %s: %s", record.input_path, exc)
                review_reasons.append("ScanTailor не справился с кадром — применён резервный режим")
                output_bgr = None

        if output_bgr is None:
            if effective_color.value == "bw" and abs(effective_contrast) >= 1:
                contrasted = self.opencv.apply_contrast(straight_bgr, effective_contrast)
                output_bgr = self.opencv.apply_color_mode(contrasted, effective_color)
            else:
                output_bgr = self.opencv.apply_color_mode(straight_bgr, effective_color)
                if abs(effective_contrast) >= 1:
                    output_bgr = self.opencv.apply_contrast(output_bgr, effective_contrast)

        record.engine_used = engine_label
        record.review_reasons = review_reasons
        record.error_message = ""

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
            record.dirty = False

        record.processing_ms = (time.perf_counter() - t0) * 1000.0
        return PreviewResult(
            source_bgr=src_bgr,
            aligned_bgr=src_bgr,
            output_bgr=output_bgr,
            quad_norm=quad_norm,
            record=record,
            engine_label=engine_label,
        )
