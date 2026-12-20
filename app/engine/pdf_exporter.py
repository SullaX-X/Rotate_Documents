from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps

from app.config import SUPPORTED_IMAGE_EXTS, natural_sort_key


def _prepare_image_for_pdf(path: Path, jpeg_quality: int = 90) -> tuple[bytes, bool]:
    """Return raw image bytes; JPEG inputs are passed through losslessly when possible."""
    ext = path.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        try:
            with Image.open(path) as im:
                if im.mode in ("RGB", "L"):
                    return path.read_bytes(), True
        except Exception:
            pass
    with Image.open(path) as im:
        fixed = ImageOps.exif_transpose(im)
        if fixed.mode not in ("RGB", "L"):
            fixed = fixed.convert("RGB")
        buf = io.BytesIO()
        fixed.save(buf, format="JPEG", quality=int(max(60, min(98, jpeg_quality))), optimize=True)
        return buf.getvalue(), True


def export_images_to_pdf(
    image_paths: list[str | os.PathLike[str]],
    pdf_path: str | os.PathLike[str],
    jpeg_quality: int = 90,
) -> int:
    """Export list of images (natural sorted) to a single PDF file. Returns page count."""
    valid_paths = sorted(
        [Path(p) for p in image_paths if Path(p).is_file()],
        key=lambda p: natural_sort_key(p),
    )
    if not valid_paths:
        raise ValueError("Нет изображений для сборки PDF")

    out_p = Path(pdf_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".~tmp_{out_p.name}")

    try:
        try:
            import img2pdf

            raw_list = [_prepare_image_for_pdf(p, jpeg_quality=jpeg_quality)[0] for p in valid_paths]
            pdf_bytes = img2pdf.convert(raw_list)
            tmp_p.write_bytes(pdf_bytes)
        except ImportError:
            pil_images: list[Image.Image] = []
            try:
                for p in valid_paths:
                    with Image.open(p) as im:
                        fixed = ImageOps.exif_transpose(im)
                        if fixed.mode != "RGB":
                            fixed = fixed.convert("RGB")
                        pil_images.append(fixed.copy())
                pil_images[0].save(
                    tmp_p,
                    format="PDF",
                    save_all=True,
                    append_images=pil_images[1:],
                    resolution=150.0,
                )
            finally:
                for im in pil_images:
                    im.close()

        tmp_p.replace(out_p)
        return len(valid_paths)
    except Exception:
        try:
            if tmp_p.exists():
                tmp_p.unlink()
        except Exception:
            pass
        raise


def export_per_folder_pdfs(
    output_root: str | os.PathLike[str],
    jpeg_quality: int = 90,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> list[str]:
    """Create one PDF per folder containing processed images inside output_root."""
    root = Path(output_root)
    if not root.is_dir():
        return []

    folders: list[tuple[Path, list[Path]]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort(key=natural_sort_key)
        imgs = [
            Path(dirpath) / fn
            for fn in filenames
            if not fn.startswith(".~tmp_") and Path(fn).suffix.lower() in SUPPORTED_IMAGE_EXTS
        ]
        if imgs:
            imgs.sort(key=natural_sort_key)
            folders.append((Path(dirpath), imgs))

    created: list[str] = []
    total = len(folders)
    for idx, (folder, imgs) in enumerate(folders, start=1):
        pdf_name = f"{folder.name}.pdf" if folder != root else f"{root.name or 'документы'}.pdf"
        pdf_path = folder.parent / pdf_name if folder != root else folder / pdf_name
        export_images_to_pdf(imgs, pdf_path, jpeg_quality=jpeg_quality)
        created.append(str(pdf_path))
        if progress_cb:
            progress_cb(idx, total, str(pdf_path))
    return created
