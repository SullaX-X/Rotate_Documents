"""ArchiveScanPro — entry point."""

from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

from app import APP_NAME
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


def main() -> int:
    log_file = _setup_logging()
    _install_excepthook(log_file)
    from app.ui.main_window import launch_app

    return launch_app()


if __name__ == "__main__":
    raise SystemExit(main())
