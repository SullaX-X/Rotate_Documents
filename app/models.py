from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from app.config import ColorMode


class DocStatus(str, Enum):
    PENDING = "pending"
    OK = "ok"
    NEEDS_REVIEW = "needs_review"
    APPROVED = "approved"
    SKIPPED = "skipped"
    ERROR = "error"

    @property
    def label(self) -> str:
        return {
            DocStatus.PENDING: "В очереди",
            DocStatus.OK: "Готов",
            DocStatus.NEEDS_REVIEW: "На проверку",
            DocStatus.APPROVED: "Одобрен",
            DocStatus.SKIPPED: "Пропущен",
            DocStatus.ERROR: "Ошибка",
        }[self]


@dataclass
class ManualOverrides:
    rotation_90: int | None = None
    deskew_angle: float | None = None
    crop_box_norm: tuple[float, float, float, float] | None = None
    quad_norm: list[list[float]] | None = None  # 4 corners [[x,y],...] normalized on source image
    color_mode: ColorMode | None = None
    contrast: int | None = None
    disable_crop: bool = False

    def has_any(self) -> bool:
        return (
            self.rotation_90 is not None
            or self.deskew_angle is not None
            or self.crop_box_norm is not None
            or self.quad_norm is not None
            or self.color_mode is not None
            or self.contrast is not None
            or self.disable_crop
        )

    def clear(self) -> None:
        self.rotation_90 = None
        self.deskew_angle = None
        self.crop_box_norm = None
        self.quad_norm = None
        self.color_mode = None
        self.contrast = None
        self.disable_crop = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "rotation_90": self.rotation_90,
            "deskew_angle": self.deskew_angle,
            "crop_box_norm": list(self.crop_box_norm) if self.crop_box_norm is not None else None,
            "quad_norm": [[round(float(p[0]), 5), round(float(p[1]), 5)] for p in self.quad_norm] if self.quad_norm is not None else None,
            "color_mode": self.color_mode.value if self.color_mode is not None else None,
            "contrast": self.contrast,
            "disable_crop": self.disable_crop,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ManualOverrides:
        if not data:
            return cls()
        crop_raw = data.get("crop_box_norm")
        crop_norm: tuple[float, float, float, float] | None = None
        if isinstance(crop_raw, (list, tuple)) and len(crop_raw) == 4:
            crop_norm = (float(crop_raw[0]), float(crop_raw[1]), float(crop_raw[2]), float(crop_raw[3]))
        quad_raw = data.get("quad_norm")
        quad_norm: list[list[float]] | None = None
        if isinstance(quad_raw, (list, tuple)) and len(quad_raw) == 4:
            quad_norm = [[float(p[0]), float(p[1])] for p in quad_raw]
        color_raw = data.get("color_mode")
        color_mode = None
        if color_raw is not None:
            try:
                color_mode = ColorMode(color_raw)
            except Exception:
                color_mode = None
        rot_raw = data.get("rotation_90")
        rot = int(rot_raw) % 360 if rot_raw is not None else None
        deskew_raw = data.get("deskew_angle")
        deskew = float(deskew_raw) if deskew_raw is not None else None
        contrast_raw = data.get("contrast")
        contrast = max(-50, min(100, int(contrast_raw))) if contrast_raw is not None else None
        return cls(
            rotation_90=rot,
            deskew_angle=deskew,
            crop_box_norm=crop_norm,
            quad_norm=quad_norm,
            color_mode=color_mode,
            contrast=contrast,
            disable_crop=bool(data.get("disable_crop", False)),
        )


@dataclass
class DocumentRecord:
    input_path: str
    rel_path: str
    output_path: str = ""
    status: DocStatus = DocStatus.PENDING
    detected_rotation_90: int = 0
    orientation_confidence: float = 0.0
    detected_skew_angle: float = 0.0
    skew_confidence: float = 0.0
    crop_box_norm: tuple[float, float, float, float] | None = None
    quad_norm: list[list[float]] | None = None
    quad_confidence: float = 0.0
    review_reasons: list[str] = field(default_factory=list)
    error_message: str = ""
    engine_used: str = ""
    overrides: ManualOverrides = field(default_factory=ManualOverrides)
    processing_ms: float = 0.0
    source_dpi: int = 150
    dirty: bool = False  # in-memory flag: True when edited by user but not yet saved to output

    def effective_rotation_90(self) -> int:
        if self.overrides.rotation_90 is not None:
            return int(self.overrides.rotation_90) % 360
        return int(self.detected_rotation_90) % 360

    def effective_deskew_angle(self) -> float:
        if self.overrides.deskew_angle is not None:
            return float(self.overrides.deskew_angle)
        return float(self.detected_skew_angle)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_path": self.input_path,
            "rel_path": self.rel_path,
            "output_path": self.output_path,
            "status": self.status.value,
            "detected_rotation_90": self.detected_rotation_90,
            "orientation_confidence": round(self.orientation_confidence, 4),
            "detected_skew_angle": round(self.detected_skew_angle, 3),
            "skew_confidence": round(self.skew_confidence, 4),
            "crop_box_norm": [round(v, 5) for v in self.crop_box_norm] if self.crop_box_norm else None,
            "quad_norm": [[round(float(p[0]), 5), round(float(p[1]), 5)] for p in self.quad_norm] if self.quad_norm else None,
            "quad_confidence": round(self.quad_confidence, 4),
            "review_reasons": list(self.review_reasons),
            "error_message": self.error_message,
            "engine_used": self.engine_used,
            "overrides": self.overrides.to_dict(),
            "processing_ms": round(self.processing_ms, 2),
            "source_dpi": self.source_dpi,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentRecord:
        crop_raw = data.get("crop_box_norm")
        crop_norm: tuple[float, float, float, float] | None = None
        if isinstance(crop_raw, (list, tuple)) and len(crop_raw) == 4:
            crop_norm = (float(crop_raw[0]), float(crop_raw[1]), float(crop_raw[2]), float(crop_raw[3]))
        quad_raw = data.get("quad_norm")
        quad_norm: list[list[float]] | None = None
        if isinstance(quad_raw, (list, tuple)) and len(quad_raw) == 4:
            quad_norm = [[float(p[0]), float(p[1])] for p in quad_raw]
        try:
            status = DocStatus(data.get("status", DocStatus.PENDING.value))
        except Exception:
            status = DocStatus.PENDING
        return cls(
            input_path=str(data.get("input_path", "")),
            rel_path=str(data.get("rel_path", "")),
            output_path=str(data.get("output_path", "")),
            status=status,
            detected_rotation_90=int(data.get("detected_rotation_90", 0)) % 360,
            orientation_confidence=float(data.get("orientation_confidence", 0.0)),
            detected_skew_angle=float(data.get("detected_skew_angle", 0.0)),
            skew_confidence=float(data.get("skew_confidence", 0.0)),
            crop_box_norm=crop_norm,
            quad_norm=quad_norm,
            quad_confidence=float(data.get("quad_confidence", 0.0)),
            review_reasons=[str(r) for r in data.get("review_reasons", [])],
            error_message=str(data.get("error_message", "")),
            engine_used=str(data.get("engine_used", "")),
            overrides=ManualOverrides.from_dict(data.get("overrides")),
            processing_ms=float(data.get("processing_ms", 0.0)),
            source_dpi=int(data.get("source_dpi", 150)),
        )
