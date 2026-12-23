"""ArchiveScanPro — entry point."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import traceback
from pathlib import Path

from app import APP_NAME, APP_VERSION
from app.config import get_settings_path


def _setup_logging() -> Path:
    log_dir = get_settings_path().parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "archivescanpro.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return log_file


def _install_excepthook(log_file: Path) -> None:
    def handle_exception(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        details = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logging.critical("Unhandled exception:\n%s", details)
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox

            if QApplication.instance() is not None:
                QMessageBox.critical(
                    None,
                    f"{APP_NAME} — непредвиденная ошибка",
                    f"Произошла ошибка:\n{exc_value}\n\nПодробности записаны в журнал:\n{log_file}",
                )
        except Exception:
            pass

    sys.excepthook = handle_exception


def _run_self_test(report_path: str | None = None) -> int:
    """Verify all bundled subsystems (AI ONNX, OpenCV, ScanTailor CLI, PDF, PySide6)."""
    import cv2
    import numpy as np

    from app.config import AppSettings, ColorMode, ContentSensitivity, OutputFormat
    from app.engine.io_utils import save_image
    from app.engine.opencv_backend import OpenCVArchivalBackend
    from app.engine.orientation_ai import OrientationAI
    from app.engine.pdf_exporter import export_images_to_pdf
    from app.engine.scantailor_backend import ScanTailorBackend

    report: dict = {
        "app": APP_NAME,
        "version": APP_VERSION,
        "platform": sys.platform,
        "frozen": bool(getattr(sys, "frozen", False)),
        "checks": {},
        "ok": True,
    }

    def record_check(name: str, passed: bool, detail: str, required: bool = True) -> None:
        report["checks"][name] = {"passed": passed, "required": required, "detail": detail}
        if required and not passed:
            report["ok"] = False

    # Synthetic white page with dark text-like horizontal lines
    img = np.full((900, 640, 3), 255, dtype=np.uint8)
    for y in range(140, 760, 42):
        cv2.rectangle(img, (90, y), (550, y + 12), (35, 35, 35), -1)
    cv2.rectangle(img, (420, 680), (540, 780), (200, 70, 50), 3)

    # 1. PySide6 import check
    try:
        from PySide6 import QtCore, QtGui, QtWidgets  # noqa: F401

        record_check("pyside6", True, "PySide6 QtWidgets/QtGui/QtCore loaded")
    except Exception as exc:
        record_check("pyside6", False, f"PySide6 load failed: {exc}")

    # 2. Local ONNX Orientation AI check
    try:
        ai = OrientationAI.shared()
        if not ai.available:
            record_check("orientation_ai", False, ai.load_error or "Model unavailable")
        else:
            pred = ai.predict(img)
            valid = pred.available and pred.detected_cw in (0, 90, 180, 270) and 0.0 <= pred.confidence <= 1.0
            record_check(
                "orientation_ai",
                valid,
                f"detected={pred.detected_cw}, fix={pred.fix_cw}, conf={pred.confidence:.3f}",
            )
    except Exception as exc:
        record_check("orientation_ai", False, f"OrientationAI error: {exc}")

    # 3. OpenCV archival engine check
    try:
        angle, s_conf = OpenCVArchivalBackend.detect_skew_angle(img)
        aligned = OpenCVArchivalBackend.rotate_deskew(img, angle, border_mode="paper")
        box, warns = OpenCVArchivalBackend.detect_content_box(
            aligned, sensitivity=ContentSensitivity.NORMAL, margins_mm=5.0, dpi=150
        )
        cx, cy, cw, ch = box
        cleaned = OpenCVArchivalBackend.apply_color_mode(aligned[cy : cy + ch, cx : cx + cw], ColorMode.CLEAN_PRINT)
        c_zero = OpenCVArchivalBackend.apply_contrast(img, 0)
        c_plus = OpenCVArchivalBackend.apply_contrast(img, 40)
        c_minus = OpenCVArchivalBackend.apply_contrast(img, -20)
        std_base = float(np.std(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))
        std_plus = float(np.std(cv2.cvtColor(c_plus, cv2.COLOR_BGR2GRAY)))
        std_minus = float(np.std(cv2.cvtColor(c_minus, cv2.COLOR_BGR2GRAY)))
        contrast_ok = (
            c_zero is img
            and c_plus.shape == img.shape
            and c_minus.shape == img.shape
            and abs(std_plus - std_base) > 0.5
            and abs(std_minus - std_base) > 0.5
        )
        ok = cleaned is not None and cleaned.size > 0 and contrast_ok
        record_check(
            "opencv_engine",
            ok,
            f"skew={angle:.1f} (conf={s_conf:.2f}), box={box}, out_shape={cleaned.shape}, "
            f"contrast_std={std_base:.1f}/{std_plus:.1f}/{std_minus:.1f}, warnings={len(warns)}",
        )
    except Exception as exc:
        record_check("opencv_engine", False, f"OpenCV error: {exc}")

    # 3b. Flatbed sheet extractor check
    try:
        from app.engine.sheet_detector import FlatbedSheetDetector

        det = FlatbedSheetDetector.detect(img, remove_spine=True)
        record_check("sheet_detector", det.box_px[2] > 100 and det.box_px[3] > 100, f"box={det.box_px}, has_lid={det.has_lid}")
    except Exception as exc:
        record_check("sheet_detector", False, f"SheetDetector error: {exc}")

    # 3c. DocAligner FastViT-SA24 4-corner trapezoid AI check
    try:
        from app.engine.docaligner_ai import DocAlignerAI, detect_document_quad, warp_perspective_quad

        da = DocAlignerAI.shared()
        if not da.available:
            record_check("docaligner_ai", False, da.load_error or "DocAligner model unavailable")
        else:
            # Draw synthetic tilted trapezoid document on gray flatbed background
            scene = np.full((900, 720, 3), 130, dtype=np.uint8)
            trap = np.array([[100, 90], [600, 120], [635, 810], [75, 790]], dtype=np.int32)
            cv2.fillConvexPoly(scene, trap, (250, 250, 250))
            for y in range(200, 710, 48):
                cv2.line(scene, (150, y), (560, y + 10), (45, 45, 45), 6)
            qdet = detect_document_quad(scene, remove_spine=False, use_ai=True)
            warped = warp_perspective_quad(scene, qdet.quad_px)
            ok = warped is not None and warped.shape[0] > 300 and warped.shape[1] > 250
            record_check(
                "docaligner_ai",
                ok,
                f"source={qdet.source}, conf={qdet.confidence:.3f}, warped_shape={warped.shape}",
            )
    except Exception as exc:
        record_check("docaligner_ai", False, f"DocAligner error: {exc}")

    # 4. ScanTailor CLI check (required on Windows; optional on macOS/Linux)
    require_st = sys.platform == "win32"
    try:
        st = ScanTailorBackend()
        avail, msg, exe = st.check_availability(force_refresh=True)
        if not avail:
            record_check("scantailor_cli", False, msg, required=require_st)
        else:
            st_page = np.full((1400, 1000, 3), 255, dtype=np.uint8)
            cv2.rectangle(st_page, (40, 40), (960, 1360), (45, 45, 45), 4)
            for y in range(110, 1300, 48):
                cv2.rectangle(st_page, (80, y), (920, y + 14), (35, 35, 35), -1)
            st_out_auto, st_meta_auto = st.process_image(
                st_page, dpi=150, settings=AppSettings(), disable_crop=False
            )
            st_out_full, st_meta_full = st.process_image(
                st_page, dpi=150, settings=AppSettings(), disable_crop=True
            )
            ah, aw = st_out_auto.shape[:2]
            fh, fw = st_out_full.shape[:2]
            ok = aw >= 650 and ah >= 900 and fw >= 650 and fh >= 900
            record_check(
                "scantailor_cli",
                ok,
                f"exe={exe}, auto_shape={st_out_auto.shape}, full_shape={st_out_full.shape}, "
                f"meta_auto={st_meta_auto}, meta_full={st_meta_full}",
                required=require_st,
            )
    except Exception as exc:
        record_check("scantailor_cli", False, f"ScanTailor error: {exc}", required=require_st)

    # 5. PDF export check
    try:
        with tempfile.TemporaryDirectory(prefix="as_selftest_") as td:
            sample_jpg = Path(td) / "page1.jpg"
            pdf_out = Path(td) / "test.pdf"
            assert save_image(sample_jpg, img, fmt=OutputFormat.JPG, jpeg_quality=90, dpi=150)
            pages = export_images_to_pdf([sample_jpg], pdf_out, jpeg_quality=90)
            size_b = pdf_out.stat().st_size if pdf_out.is_file() else 0
            record_check("pdf_export", pages == 1 and size_b > 500, f"pages={pages}, bytes={size_b}")
    except Exception as exc:
        record_check("pdf_export", False, f"PDF export error: {exc}")

    text = json.dumps(report, ensure_ascii=False, indent=2)
    if report_path:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(text, encoding="utf-8")
    try:
        print(text)
    except Exception:
        pass
    return 0 if report["ok"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-report", default=None)
    args, _unknown = parser.parse_known_args()

    if args.self_test:
        return _run_self_test(args.self_test_report)

    log_file = _setup_logging()
    _install_excepthook(log_file)
    from app.ui.main_window import launch_app

    return launch_app()


if __name__ == "__main__":
    raise SystemExit(main())
