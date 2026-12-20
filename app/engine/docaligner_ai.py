from __future__ import annotations

import logging
import math
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.config import get_app_base_dir
from app.engine.sheet_detector import FlatbedSheetDetector

logger = logging.getLogger(__name__)

MODEL_FILENAME = "fastvit_sa24_h_e_bifpn_256_fp32.onnx"


def order_quad(pts: np.ndarray | list[list[float]]) -> np.ndarray:
    """Order 4 corner points as float32 [TL, TR, BR, BL]."""
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = arr.sum(axis=1)
    d = np.diff(arr, axis=1).ravel()
    return np.float32(
        [
            arr[int(np.argmin(s))],  # top-left
            arr[int(np.argmin(d))],  # top-right
            arr[int(np.argmax(s))],  # bottom-right
            arr[int(np.argmax(d))],  # bottom-left
        ]
    )


def full_page_quad_norm() -> list[list[float]]:
    return [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


def is_full_page_quad(quad_norm: list[list[float]] | None, tol: float = 0.008) -> bool:
    if quad_norm is None or len(quad_norm) != 4:
        return True
    target = full_page_quad_norm()
    return all(
        abs(float(quad_norm[i][0]) - target[i][0]) <= tol
        and abs(float(quad_norm[i][1]) - target[i][1]) <= tol
        for i in range(4)
    )


def quad_norm_to_px(quad_norm: list[list[float]], w: int, h: int) -> np.ndarray:
    pts = np.zeros((4, 2), dtype=np.float32)
    for i in range(4):
        pts[i, 0] = max(0.0, min(float(w - 1), float(quad_norm[i][0]) * max(1, w - 1)))
        pts[i, 1] = max(0.0, min(float(h - 1), float(quad_norm[i][1]) * max(1, h - 1)))
    return order_quad(pts)


def quad_px_to_norm(quad_px: np.ndarray, w: int, h: int) -> list[list[float]]:
    den_x = float(max(1, w - 1))
    den_y = float(max(1, h - 1))
    out: list[list[float]] = []
    for i in range(4):
        nx = max(0.0, min(1.0, float(quad_px[i, 0]) / den_x))
        ny = max(0.0, min(1.0, float(quad_px[i, 1]) / den_y))
        out.append([round(nx, 5), round(ny, 5)])
    return out


def quad_is_geometrically_valid(quad: np.ndarray | None, w: int, h: int) -> bool:
    """Validate convex quadrilateral, meaningful area, sensible corner angles, and edge balance."""
    if quad is None or quad.shape != (4, 2):
        return False
    if not cv2.isContourConvex(np.rint(quad).astype(np.int32)):
        return False
    area = float(cv2.contourArea(quad))
    if area < w * h * 0.20:
        return False
    for i in range(4):
        p_prev = quad[(i - 1) % 4]
        p_curr = quad[i]
        p_next = quad[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 20.0 or n2 < 20.0:
            return False
        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        deg = math.degrees(math.acos(cos_a))
        if deg < 72.0 or deg > 108.0:
            return False
    w_top = float(np.linalg.norm(quad[1] - quad[0]))
    w_bot = float(np.linalg.norm(quad[2] - quad[3]))
    h_left = float(np.linalg.norm(quad[3] - quad[0]))
    h_right = float(np.linalg.norm(quad[2] - quad[1]))
    if not (0.75 <= w_top / max(1.0, w_bot) <= 1.33):
        return False
    if not (0.75 <= h_left / max(1.0, h_right) <= 1.33):
        return False
    return True


def warp_perspective_quad(img_bgr: np.ndarray, quad_px: np.ndarray) -> np.ndarray:
    """Apply 4-point perspective transform straightening any trapezoid/skewed sheet into a crisp rectangle."""
    q = order_quad(quad_px)
    tl, tr, br, bl = q
    out_w = max(32, int(round(max(float(np.linalg.norm(tr - tl)), float(np.linalg.norm(br - bl))))))
    out_h = max(32, int(round(max(float(np.linalg.norm(bl - tl)), float(np.linalg.norm(br - tr))))))
    dst = np.float32([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]])
    mat = cv2.getPerspectiveTransform(q, dst)
    if abs(float(np.linalg.det(mat))) < 1e-10:
        return img_bgr.copy()
    return cv2.warpPerspective(
        img_bgr,
        mat,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


@dataclass
class QuadDetection:
    quad_px: np.ndarray  # (4, 2) float32 ordered [TL, TR, BR, BL]
    confidence: float
    source: str  # "docaligner_ai" | "sheet_detector" | "full_page"
    spine_x: int | None = None


class DocAlignerAI:
    """Thread-safe local ONNX 4-corner document & trapezoid detector (DocAligner FastViT-SA24)."""

    _instance: DocAlignerAI | None = None
    _init_lock = threading.Lock()

    def __init__(self, model_path: str | Path | None = None) -> None:
        self._session = None
        self._input_name: str = ""
        self._output_names: list[str] = []
        self._available: bool = False
        self._load_error: str = ""
        self._load_model(model_path)

    @classmethod
    def shared(cls) -> DocAlignerAI:
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @property
    def available(self) -> bool:
        return self._available

    @property
    def load_error(self) -> str:
        return self._load_error

    @staticmethod
    def find_model_path() -> Path | None:
        candidates: list[Path] = []
        if getattr(sys, "_MEIPASS", None):
            mp = Path(sys._MEIPASS)
            candidates.append(mp / "models" / MODEL_FILENAME)
        base = get_app_base_dir()
        candidates.append(base / "models" / MODEL_FILENAME)
        candidates.append(base / "_internal" / "models" / MODEL_FILENAME)
        candidates.append(Path(__file__).resolve().parent.parent.parent / "models" / MODEL_FILENAME)
        for c in candidates:
            if c.is_file():
                return c
        return None

    def _load_model(self, explicit_path: str | Path | None) -> None:
        try:
            import onnxruntime as ort

            model_path = Path(explicit_path) if explicit_path else self.find_model_path()
            if model_path is None or not model_path.is_file():
                self._load_error = f"Модель {MODEL_FILENAME} не найдена"
                logger.warning(self._load_error)
                return

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self._input_name = self._session.get_inputs()[0].name
            self._output_names = [o.name for o in self._session.get_outputs()]
            self._available = True
            logger.info("Loaded DocAlignerAI model from %s", model_path)
        except Exception as exc:
            self._load_error = f"Не удалось загрузить DocAligner: {exc}"
            logger.warning(self._load_error)
            self._available = False

    def detect_raw(self, img_bgr: np.ndarray, pad_border: float = 0.05) -> tuple[np.ndarray | None, float]:
        """Run FastViT-SA24 heatmap detector and return (ordered_4_corners_px | None, min_corner_conf)."""
        if not self._available or self._session is None or img_bgr is None or img_bgr.size == 0:
            return None, 0.0
        try:
            h, w = img_bgr.shape[:2]
            px = int(round(w * pad_border))
            py = int(round(h * pad_border))
            if px > 0 or py > 0:
                padded = cv2.copyMakeBorder(
                    img_bgr, py, py, px, px, cv2.BORDER_CONSTANT, value=(120, 120, 120)
                )
            else:
                padded = img_bgr
            ph, pw = padded.shape[:2]
            resized = cv2.resize(padded, (256, 256), interpolation=cv2.INTER_LINEAR)
            inp = np.ascontiguousarray(resized.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0

            raw_outputs = self._session.run(None, {self._input_name: inp})
            outputs = dict(zip(self._output_names, raw_outputs))
            if "heatmap" not in outputs:
                return None, 0.0

            heatmaps = outputs["heatmap"][0]
            pts: list[list[float]] = []
            peaks: list[float] = []
            for k in range(4):
                plane = heatmaps[k]
                peaks.append(float(plane.max()))
                plane_up = cv2.resize(plane, (pw, ph), interpolation=cv2.INTER_LINEAR)
                plane_up[plane_up < 0.30] = 0.0
                _, bw = cv2.threshold(
                    np.uint8(np.clip(plane_up * 255.0, 0, 255)),
                    0,
                    255,
                    cv2.THRESH_BINARY + cv2.THRESH_OTSU,
                )
                cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                valid = [c for c in cnts if len(c) > 2 and cv2.contourArea(c) > 0]
                if not valid:
                    continue
                largest = max(valid, key=cv2.contourArea)
                mom = cv2.moments(largest)
                cx = mom["m10"] / (mom["m00"] + 1e-5) - px
                cy = mom["m01"] / (mom["m00"] + 1e-5) - py
                pts.append([max(0.0, min(float(w - 1), cx)), max(0.0, min(float(h - 1), cy))])

            conf = float(min(peaks)) if peaks else 0.0
            if len(pts) != 4:
                return None, conf
            quad = order_quad(pts)
            if not quad_is_geometrically_valid(quad, w, h):
                return None, conf
            return quad, conf
        except Exception as exc:
            logger.exception("DocAlignerAI inference failed: %s", exc)
            return None, 0.0


def detect_document_quad(
    img_bgr: np.ndarray,
    remove_spine: bool = True,
    use_ai: bool = True,
    pad_margin_px: float = 5.0,
) -> QuadDetection:
    """Hybrid 4-corner trapezoid detection: DocAligner FastViT-SA24 fused with FlatbedSheetDetector."""
    h, w = img_bgr.shape[:2]
    det = FlatbedSheetDetector.detect(img_bgr, remove_spine=remove_spine)
    sx, sy, sw, sh = det.box_px
    sheet_quad = np.float32([[sx, sy], [sx + sw - 1, sy], [sx + sw - 1, sy + sh - 1], [sx, sy + sh - 1]])
    sheet_cropped = (sw < w * 0.985) or (sh < h * 0.985)

    ai_quad: np.ndarray | None = None
    ai_conf = 0.0
    if use_ai:
        ai_quad, ai_conf = DocAlignerAI.shared().detect_raw(img_bgr)

    if ai_quad is not None and ai_conf >= 0.45:
        area_ratio = float(cv2.contourArea(ai_quad)) / float(max(1, w * h))
        # Guard against grabbing an inner stamped box/sub-card on already-cropped pages without a scanner lid
        if not det.has_lid and area_ratio < 0.55 and ai_conf < 0.85:
            ai_quad = None

    if ai_quad is not None and ai_conf >= 0.45:
        q = ai_quad.copy()
        # If DocAligner grabbed the left stub/cover while SheetDetector located a genuine folder spine,
        # tighten the left trapezoid edge onto the spine crease cleanly.
        if remove_spine and det.spine_x is not None:
            left_avg = float((q[0, 0] + q[3, 0]) * 0.5)
            if left_avg < w * 0.15 and det.spine_x > left_avg + w * 0.08:
                q[0, 0] = max(q[0, 0], float(det.spine_x))
                q[3, 0] = max(q[3, 0], float(det.spine_x))

        # Apply small outward safety margin so ink/borders right along the paper edge stay intact
        if pad_margin_px > 0:
            cx = float(q[:, 0].mean())
            cy = float(q[:, 1].mean())
            for i in range(4):
                q[i, 0] = float(np.clip(q[i, 0] + (pad_margin_px if q[i, 0] > cx else -pad_margin_px), 0, w - 1))
                q[i, 1] = float(np.clip(q[i, 1] + (pad_margin_px if q[i, 1] > cy else -pad_margin_px), 0, h - 1))

        if quad_is_geometrically_valid(q, w, h):
            return QuadDetection(
                quad_px=order_quad(q),
                confidence=round(ai_conf, 4),
                source="docaligner_ai",
                spine_x=det.spine_x,
            )

    return QuadDetection(
        quad_px=sheet_quad,
        confidence=round(ai_conf, 4),
        source="sheet_detector" if sheet_cropped else "full_page",
        spine_x=det.spine_x,
    )
