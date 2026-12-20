from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.config import OutputFormat


def read_image(path: str | os.PathLike[str]) -> np.ndarray | None:
    """Safely load BGR image from path with Unicode/Cyrillic characters and EXIF orientation."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        # Handle EXIF orientation cleanly via Pillow first for JPEGs, then fallback to cv2.imdecode
        data = p.read_bytes()
        if not data:
            return None
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            # Check EXIF orientation tag only if JPEG/TIFF (avoids double-decoding PNG/BMP)
            ext = p.suffix.lower()
            if ext in {".jpg", ".jpeg", ".tif", ".tiff"}:
                try:
                    with Image.open(p) as pil_im:
                        exif = pil_im.getexif()
                        orient = exif.get(274, 1) if exif else 1
                        if orient in {2, 3, 4, 5, 6, 7, 8}:
                            fixed = ImageOps.exif_transpose(pil_im).convert("RGB")
                            img = cv2.cvtColor(np.asarray(fixed), cv2.COLOR_RGB2BGR)
                except Exception:
                    pass
            return img
    except Exception:
        pass
    try:
        with Image.open(p) as pil_im:
            rgb = ImageOps.exif_transpose(pil_im).convert("RGB")
            return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def save_image(
    path: str | os.PathLike[str],
    img_bgr: np.ndarray,
    fmt: OutputFormat = OutputFormat.JPG,
    jpeg_quality: int = 92,
    dpi: int | None = None,
) -> bool:
    """Safely write BGR image to path supporting Unicode/Cyrillic paths and DPI metadata."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = p.with_name(f".~tmp_{p.name}")

    try:
        if img_bgr.ndim == 2:
            pil_img = Image.fromarray(img_bgr, mode="L")
        elif img_bgr.shape[2] == 4:
            pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2RGB), mode="RGB")
        else:
            pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), mode="RGB")

        save_kwargs: dict = {}
        if dpi and dpi > 0:
            save_kwargs["dpi"] = (int(dpi), int(dpi))

        if fmt == OutputFormat.JPG:
            pil_format = "JPEG"
            save_kwargs["quality"] = int(max(50, min(100, jpeg_quality)))
            save_kwargs["optimize"] = True
        elif fmt == OutputFormat.PNG:
            pil_format = "PNG"
            save_kwargs["compress_level"] = 4
        else:
            pil_format = "TIFF"
            save_kwargs["compression"] = "tiff_lzw"

        with open(tmp_path, "wb") as f:
            pil_img.save(f, format=pil_format, **save_kwargs)

        tmp_path.replace(p)
        return True
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
        return False


def get_image_dpi(path: str | os.PathLike[str], img_shape: tuple[int, ...] | None = None) -> int:
    """Read image DPI metadata or estimate reasonable DPI for archival scans."""
    try:
        with Image.open(path) as im:
            dpi_info = im.info.get("dpi")
            if dpi_info and isinstance(dpi_info, (tuple, list)) and dpi_info[0]:
                dpi_val = int(round(float(dpi_info[0])))
                if 72 <= dpi_val <= 1200:
                    return dpi_val
    except Exception:
        pass
    if img_shape is not None and len(img_shape) >= 2:
        h, w = img_shape[:2]
        long_side = max(h, w)
        if long_side >= 3000:
            return 300
        if long_side >= 2000:
            return 200
        return 120
    return 150


def rotate_90_cw(img: np.ndarray, degrees_cw: int) -> np.ndarray:
    """Rotate image clockwise by a multiple of 90 degrees."""
    deg = int(round(degrees_cw)) % 360
    if deg == 0:
        return img
    if deg == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def norm_to_px_box(
    norm_box: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int]:
    """Convert normalized (x, y, w, h) in [0..1] to clamped pixel (x, y, w, h)."""
    nx, ny, nw, nh = norm_box
    nx = max(0.0, min(0.99, float(nx)))
    ny = max(0.0, min(0.99, float(ny)))
    nw = max(0.01, min(1.0 - nx, float(nw)))
    nh = max(0.01, min(1.0 - ny, float(nh)))

    x = int(round(nx * img_w))
    y = int(round(ny * img_h))
    w = max(1, int(round(nw * img_w)))
    h = max(1, int(round(nh * img_h)))
    w = min(w, img_w - x)
    h = min(h, img_h - y)
    return x, y, w, h


def px_to_norm_box(
    px_box: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float]:
    """Convert pixel (x, y, w, h) to normalized (x, y, w, h) in [0..1]."""
    x, y, w, h = px_box
    img_w = max(1, img_w)
    img_h = max(1, img_h)
    nx = max(0.0, min(0.99, x / img_w))
    ny = max(0.0, min(0.99, y / img_h))
    nw = max(0.01, min(1.0 - nx, w / img_w))
    nh = max(0.01, min(1.0 - ny, h / img_h))
    return (nx, ny, nw, nh)


def ensure_output_path(
    input_path: str,
    input_root: str | None,
    output_root: str,
    fmt: OutputFormat,
    preserve_structure: bool = True,
) -> tuple[str, str]:
    """Compute (rel_path, output_path) preserving folder hierarchy and changing extension."""
    in_p = Path(input_path)
    out_r = Path(output_root)
    if input_root and preserve_structure:
        try:
            rel = in_p.resolve().relative_to(Path(input_root).resolve())
        except Exception:
            rel = Path(in_p.name)
    else:
        rel = Path(in_p.name)

    out_rel = rel.with_suffix(fmt.ext)
    return str(rel), str(out_r / out_rel)
