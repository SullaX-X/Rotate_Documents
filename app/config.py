from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import asdict, dataclass, fields
from enum import Enum
from pathlib import Path
from typing import Any


SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
CHECKPOINT_FILENAME = ".archivescan_state.jsonl"
SETTINGS_FILENAME = "settings.json"


class EngineMode(str, Enum):
    AUTO = "auto"
    SCANTAILOR = "scantailor"
    OPENCV = "opencv"

    @property
    def label(self) -> str:
        return {
            EngineMode.AUTO: "Нейросети (DocAligner + ИИ)",
            EngineMode.SCANTAILOR: "ScanTailor CLI + ИИ",
            EngineMode.OPENCV: "OpenCV + ИИ (без DocAligner)",
        }[self]


class ColorMode(str, Enum):
    NATURAL = "natural"
    CLEAN_PRINT = "clean_print"
    BW = "bw"

    @property
    def label(self) -> str:
        return {
            ColorMode.NATURAL: "Естественный цвет",
            ColorMode.CLEAN_PRINT: "Очистка фона для печати",
            ColorMode.BW: "Ч/Б контрастный",
        }[self]


class ContentSensitivity(str, Enum):
    CAUTIOUS = "cautious"
    NORMAL = "normal"
    AGGRESSIVE = "aggressive"

    @property
    def label(self) -> str:
        return {
            ContentSensitivity.CAUTIOUS: "Осторожный (больше полей)",
            ContentSensitivity.NORMAL: "Обычный",
            ContentSensitivity.AGGRESSIVE: "Узкий захват",
        }[self]


class OutputFormat(str, Enum):
    JPG = "jpg"
    PNG = "png"
    TIFF = "tiff"

    @property
    def label(self) -> str:
        return {
            OutputFormat.JPG: "JPG",
            OutputFormat.PNG: "PNG",
            OutputFormat.TIFF: "TIFF",
        }[self]

    @property
    def ext(self) -> str:
        return {
            OutputFormat.JPG: ".jpg",
            OutputFormat.PNG: ".png",
            OutputFormat.TIFF: ".tif",
        }[self]


LAYOUT_MODES = [
    ("1", "1 страница (обычный)"),
    ("0", "Автоопределение"),
    ("2", "Разворот (2 страницы)"),
]


def _default_workers() -> int:
    cpu = os.cpu_count() or 4
    return max(1, min(cpu, 6))


@dataclass
class AppSettings:
    engine_mode: EngineMode = EngineMode.AUTO
    color_mode: ColorMode = ColorMode.NATURAL
    sensitivity: ContentSensitivity = ContentSensitivity.NORMAL
    margins_mm: float = 5.0
    layout_mode: str = "1"
    enable_ai_orientation: bool = True
    ai_confidence_threshold: float = 0.75
    enable_deskew: bool = True
    enable_crop: bool = True
    enable_sheet_extract: bool = True
    remove_folder_spine: bool = True
    output_format: OutputFormat = OutputFormat.JPG
    jpeg_quality: int = 92
    contrast: int = 0
    auto_pdf_per_folder: bool = False
    max_workers: int = _default_workers()
    theme: str = "dark"
    scantailor_cli_path: str = ""
    preserve_folder_structure: bool = True
    last_input_dir: str = ""
    last_output_dir: str = ""

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        for key, value in list(raw.items()):
            if isinstance(value, Enum):
                raw[key] = value.value
        return raw

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppSettings:
        valid_names = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        for k, v in data.items():
            if k not in valid_names:
                continue
            try:
                if k == "engine_mode":
                    kwargs[k] = EngineMode(v)
                elif k == "color_mode":
                    kwargs[k] = ColorMode(v)
                elif k == "sensitivity":
                    kwargs[k] = ContentSensitivity(v)
                elif k == "output_format":
                    kwargs[k] = OutputFormat(v)
                elif k == "margins_mm":
                    kwargs[k] = max(0.0, min(30.0, float(v)))
                elif k == "ai_confidence_threshold":
                    kwargs[k] = max(0.3, min(0.99, float(v)))
                elif k == "jpeg_quality":
                    kwargs[k] = max(50, min(100, int(v)))
                elif k == "contrast":
                    kwargs[k] = max(-50, min(100, int(v)))
                elif k == "max_workers":
                    kwargs[k] = max(1, min(16, int(v)))
                elif k == "layout_mode":
                    kwargs[k] = str(v) if str(v) in {"0", "1", "2"} else "1"
                elif k == "theme":
                    kwargs[k] = "light" if v == "light" else "dark"
                elif k in ("enable_ai_orientation", "enable_deskew", "enable_crop", "enable_sheet_extract", "remove_folder_spine", "auto_pdf_per_folder", "preserve_folder_structure"):
                    kwargs[k] = bool(v)
                else:
                    kwargs[k] = v
            except Exception:
                continue
        return cls(**kwargs)


def get_app_base_dir() -> Path:
    """Return directory containing executable (frozen) or project root."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_settings_path() -> Path:
    """Return writable config path for settings.json."""
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        if appdata:
            p = Path(appdata) / "ArchiveScanPro"
            p.mkdir(parents=True, exist_ok=True)
            return p / SETTINGS_FILENAME
    elif sys.platform == "darwin":
        p = Path.home() / "Library" / "Application Support" / "ArchiveScanPro"
        p.mkdir(parents=True, exist_ok=True)
        return p / SETTINGS_FILENAME
    p = Path.home() / ".config" / "ArchiveScanPro"
    p.mkdir(parents=True, exist_ok=True)
    return p / SETTINGS_FILENAME


def load_settings(path: Path | None = None) -> AppSettings:
    target = path or get_settings_path()
    if not target.exists():
        return AppSettings()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return AppSettings.from_dict(data)
    except Exception:
        pass
    return AppSettings()


def save_settings(settings: AppSettings, path: Path | None = None) -> None:
    target = path or get_settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(settings.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(target)


_NATURAL_RE = re.compile(r"(\d+)")


def natural_sort_key(path: str | os.PathLike[str]) -> list[tuple[int, int | str]]:
    """Sort key ensuring 1.jpg, 2.jpg, ..., 10.jpg, ..., 103.jpg order."""
    text = str(path).lower()
    parts = _NATURAL_RE.split(text)
    key: list[tuple[int, int | str]] = []
    for part in parts:
        if not part:
            continue
        if part.isdigit():
            key.append((0, int(part)))
        else:
            key.append((1, part))
    return key
