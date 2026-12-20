from __future__ import annotations

import logging
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


@dataclass
class OrientationPrediction:
    detected_cw: int  # Angle the document is currently rotated CW: 0, 90, 180, 270
    fix_cw: int  # CW rotation needed to make document upright: (360 - detected_cw) % 360
    confidence: float  # Probability [0..1]
    probs: dict[int, float]
    available: bool = True


class OrientationAI:
    """Thread-safe local ONNX document orientation classifier (0/90/180/270)."""

    _instance: OrientationAI | None = None
    _init_lock = threading.Lock()

    def __init__(self, model_path: str | Path | None = None) -> None:
        self._session = None
        self._input_name: str = ""
        self._labels: list[int] = [0, 90, 180, 270]
        self._available: bool = False
        self._load_error: str = ""
        self._load_model(model_path)

    @classmethod
    def shared(cls) -> OrientationAI:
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
            candidates.append(mp / "rapid_orientation" / "models" / "rapid_orientation.onnx")
            candidates.append(mp / "models" / "rapid_orientation.onnx")

        try:
            import rapid_orientation

            pkg_dir = Path(rapid_orientation.__file__).resolve().parent
            candidates.append(pkg_dir / "models" / "rapid_orientation.onnx")
        except Exception:
            pass

        base = Path(__file__).resolve().parent.parent.parent
        candidates.append(base / "models" / "rapid_orientation.onnx")

        for c in candidates:
            if c.is_file():
                return c
        return None

    def _load_model(self, explicit_path: str | Path | None) -> None:
        try:
            import onnxruntime as ort

            model_path = Path(explicit_path) if explicit_path else self.find_model_path()
            if model_path is None or not model_path.is_file():
                self._load_error = "ONNX-модель ориентации (rapid_orientation.onnx) не найдена"
                logger.warning(self._load_error)
                return

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_opts.intra_op_num_threads = 2
            sess_opts.inter_op_num_threads = 1

            providers = ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)
            self._input_name = self._session.get_inputs()[0].name
            self._available = True
            logger.info("Loaded OrientationAI model from %s", model_path)
        except Exception as exc:
            self._load_error = f"Не удалось загрузить ИИ ориентации: {exc}"
            logger.warning(self._load_error)
            self._available = False

    @staticmethod
    def _preprocess_crop(crop_bgr: np.ndarray) -> np.ndarray:
        """Prepare a 224x224 CHW float32 tensor matching rapid_orientation training format."""
        h, w = crop_bgr.shape[:2]
        short = min(h, w)
        if short < 1:
            crop_bgr = np.full((224, 224, 3), 255, dtype=np.uint8)
            h, w = 224, 224
            short = 224
        scale = 256.0 / float(short)
        nw = max(224, int(round(w * scale)))
        nh = max(224, int(round(h * scale)))
        resized = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
        xs = (nw - 224) // 2
        ys = (nh - 224) // 2
        patch = resized[ys : ys + 224, xs : xs + 224, :]
        # RapidOrientation passes BGR directly via cv2; keep consistent with bundled model
        norm = (patch.astype(np.float32) * (1.0 / 255.0) - _IMAGENET_MEAN) / _IMAGENET_STD
        return norm.transpose((2, 0, 1))

    @staticmethod
    def _to_probs(raw_output: np.ndarray) -> np.ndarray:
        """Convert model output rows (N, 4) into averaged probabilities (4,)."""
        sums = raw_output.sum(axis=1)
        if np.allclose(sums, 1.0, atol=0.05) and float(raw_output.min()) >= -1e-4:
            probs = np.clip(raw_output, 0.0, 1.0)
        else:
            shifted = raw_output - raw_output.max(axis=1, keepdims=True)
            exp = np.exp(shifted)
            probs = exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-9)
        return probs.mean(axis=0)

    def _run_batch(self, crops: list[np.ndarray]) -> np.ndarray:
        batch = np.stack([self._preprocess_crop(c) for c in crops], axis=0).astype(np.float32)
        out = self._session.run(None, {self._input_name: batch})[0]
        return self._to_probs(out)

    @staticmethod
    def _extract_crops(img_bgr: np.ndarray, multi: bool) -> list[np.ndarray]:
        h, w = img_bgr.shape[:2]
        if not multi:
            return [img_bgr]

        crops: list[np.ndarray] = [img_bgr]
        aspect = w / float(max(1, h))
        if aspect >= 1.35:
            # Wide landscape / spread / receipt: add left and right overlapping crops
            cw = max(int(h * 1.1), int(w * 0.55))
            cw = min(cw, w)
            crops.append(img_bgr[:, :cw])
            crops.append(img_bgr[:, w - cw :])
        elif aspect <= 0.74:
            # Tall portrait / narrow strip: add top and bottom overlapping crops
            ch = max(int(w * 1.1), int(h * 0.55))
            ch = min(ch, h)
            crops.append(img_bgr[:ch, :])
            crops.append(img_bgr[h - ch :, :])
        else:
            # Near-square: add zoomed center 75% crop
            mx = int(w * 0.125)
            my = int(h * 0.125)
            if w - 2 * mx >= 100 and h - 2 * my >= 100:
                crops.append(img_bgr[my : h - my, mx : w - mx])
        return crops

    def predict(self, img_bgr: np.ndarray) -> OrientationPrediction:
        if not self._available or self._session is None or img_bgr is None or img_bgr.size == 0:
            return OrientationPrediction(
                detected_cw=0,
                fix_cw=0,
                confidence=0.0,
                probs={0: 0.25, 90: 0.25, 180: 0.25, 270: 0.25},
                available=False,
            )

        try:
            # Fast single-crop pass first (3x faster than default batch=3 duplicate crops)
            probs = self._run_batch([img_bgr])
            top_idx = int(np.argmax(probs))
            top_conf = float(probs[top_idx])

            # If ambiguous (< 0.82), re-evaluate with 3 complementary crops (top/bottom or left/right)
            if top_conf < 0.82:
                multi_crops = self._extract_crops(img_bgr, multi=True)
                if len(multi_crops) > 1:
                    probs_multi = self._run_batch(multi_crops)
                    # Blend center + multi-crop gently favoring multi-crop consensus
                    probs = 0.35 * probs + 0.65 * probs_multi
                    top_idx = int(np.argmax(probs))
                    top_conf = float(probs[top_idx])

            detected_cw = self._labels[top_idx]
            fix_cw = (360 - detected_cw) % 360
            prob_dict = {int(self._labels[i]): round(float(probs[i]), 4) for i in range(4)}
            return OrientationPrediction(
                detected_cw=detected_cw,
                fix_cw=fix_cw,
                confidence=round(top_conf, 4),
                probs=prob_dict,
                available=True,
            )
        except Exception as exc:
            logger.exception("OrientationAI inference failed: %s", exc)
            return OrientationPrediction(
                detected_cw=0,
                fix_cw=0,
                confidence=0.0,
                probs={0: 0.25, 90: 0.25, 180: 0.25, 270: 0.25},
                available=False,
            )
