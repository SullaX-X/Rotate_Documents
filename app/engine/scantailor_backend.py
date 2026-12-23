from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from app.config import AppSettings, ColorMode, OutputFormat, get_app_base_dir
from app.engine.io_utils import read_image, save_image

logger = logging.getLogger(__name__)

REQUIRED_WINDOWS_DLLS = (
    "QtCore4.dll",
    "QtGui4.dll",
    "QtXml4.dll",
    "libtiff.dll",
)


class ScanTailorBackend:
    """Wrapper around official scantailor-cli.exe with DLL checks and ASCII temp staging."""

    def __init__(self) -> None:
        self._cached_key: tuple[str, ...] | None = None
        self._cached_result: tuple[bool, str, Path | None] = (False, "", None)

    @staticmethod
    def find_executable(custom_path: str = "") -> Path | None:
        candidates: list[Path] = []
        if custom_path:
            candidates.append(Path(custom_path))

        base_dir = get_app_base_dir()
        meipass = Path(getattr(sys, "_MEIPASS", "")) if getattr(sys, "_MEIPASS", None) else None

        rel_candidates = [
            Path("bin") / "scantailor" / "scantailor-cli.exe",
            Path("scantailor-cli.exe"),
        ]
        for rel in rel_candidates:
            candidates.append(base_dir / rel)
            if meipass is not None:
                candidates.append(meipass / rel)

        if sys.platform == "win32":
            candidates.extend(
                [
                    Path(r"C:\Program Files\Scan Tailor\scantailor-cli.exe"),
                    Path(r"C:\Program Files (x86)\Scan Tailor\scantailor-cli.exe"),
                    Path(r"C:\Program Files\ScanTailor Advanced\scantailor-cli.exe"),
                    Path(r"C:\Program Files\ScanTailor\scantailor-cli.exe"),
                ]
            )

        for cand in candidates:
            if cand and cand.is_file():
                return cand.resolve()

        which_hit = shutil.which("scantailor-cli.exe") or shutil.which("scantailor-cli")
        if which_hit:
            return Path(which_hit).resolve()
        return None

    @staticmethod
    def find_missing_dlls(exe_path: Path) -> list[str]:
        if sys.platform != "win32":
            return []
        missing: list[str] = []
        exe_dir = exe_path.parent
        path_dirs = [Path(p) for p in os.environ.get("PATH", "").split(os.pathsep) if p]
        search_dirs = [exe_dir, *path_dirs]
        for dll in REQUIRED_WINDOWS_DLLS:
            if not any((d / dll).is_file() for d in search_dirs):
                missing.append(dll)
        return missing

    def check_availability(self, custom_path: str = "", force_refresh: bool = False) -> tuple[bool, str, Path | None]:
        exe = self.find_executable(custom_path)
        cache_key = (sys.platform, str(exe) if exe else "", custom_path)
        if not force_refresh and self._cached_key == cache_key:
            return self._cached_result

        if exe is None:
            res = (False, "scantailor-cli не найден — используется встроенный движок OpenCV + ИИ", None)
        elif sys.platform != "win32" and exe.suffix.lower() == ".exe":
            res = (
                False,
                f"Найден Windows-файл {exe.name} (на macOS/Linux работает встроенный OpenCV + ИИ)",
                exe,
            )
        else:
            missing_dlls = self.find_missing_dlls(exe)
            if missing_dlls:
                dll_list = ", ".join(missing_dlls)
                res = (
                    False,
                    f"Рядом с {exe.name} не хватает библиотек: {dll_list}. Используется встроенный OpenCV + ИИ.",
                    exe,
                )
            else:
                try:
                    kwargs: dict = {"capture_output": True, "text": True, "timeout": 8}
                    if sys.platform == "win32":
                        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    proc = subprocess.run([str(exe), "--help"], **kwargs)
                    if proc.returncode in (0, 1) and ("Scan Tailor" in (proc.stdout + proc.stderr) or "options" in (proc.stdout + proc.stderr).lower()):
                        res = (True, f"ScanTailor CLI готов ({exe.name})", exe)
                    else:
                        res = (True, f"ScanTailor CLI найден ({exe.name})", exe)
                except Exception as exc:
                    res = (False, f"Не удалось запустить {exe.name}: {exc}", exe)

        self._cached_key = cache_key
        self._cached_result = res
        return res

    def process_image(
        self,
        img_bgr: np.ndarray,
        dpi: int,
        settings: AppSettings,
        manual_angle: float | None = None,
        manual_crop_px: tuple[int, int, int, int] | None = None,
        color_mode_override: ColorMode | None = None,
        disable_crop: bool = False,
    ) -> tuple[np.ndarray, dict]:
        available, reason, exe_path = self.check_availability(settings.scantailor_cli_path)
        if not available or exe_path is None:
            raise RuntimeError(reason)

        effective_color = color_mode_override or settings.color_mode
        dpi = max(72, min(600, int(dpi or 150)))
        temp_dir = Path(tempfile.mkdtemp(prefix="as_st_"))
        try:
            in_dir = temp_dir / "in"
            out_dir = temp_dir / "out"
            in_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            work_img = img_bgr
            if manual_crop_px is not None and not (disable_crop or not settings.enable_crop):
                ih, iw = img_bgr.shape[:2]
                cx, cy, cw, ch = manual_crop_px
                x1 = max(0, min(iw - 1, int(cx)))
                y1 = max(0, min(ih - 1, int(cy)))
                x2 = max(x1 + 1, min(iw, int(cx + cw)))
                y2 = max(y1 + 1, min(ih, int(cy + ch)))
                work_img = img_bgr[y1:y2, x1:x2]

            in_file = in_dir / "page.tif"
            if not save_image(in_file, work_img, OutputFormat.TIFF, dpi=dpi):
                raise RuntimeError("Не удалось сохранить временный TIFF для ScanTailor")

            crop_disabled = bool(disable_crop or not settings.enable_crop or manual_crop_px is not None)
            margins_val = 0.0 if crop_disabled else settings.margins_mm

            cmd = [
                str(exe_path),
                "--start-filter=1",
                "--end-filter=6",
                f"--layout={settings.layout_mode}",
                f"--dpi={dpi}",
                f"--output-dpi={dpi}",
                f"--margins={margins_val:.1f}",
                "--alignment=center",
            ]

            if manual_angle is not None:
                # ScanTailor --rotate uses clockwise degrees in [0..360)
                st_angle = (-float(manual_angle)) % 360.0
                cmd.append(f"--rotate={st_angle:.2f}")
            elif settings.enable_deskew:
                cmd.append("--deskew=auto")
            else:
                cmd.append("--rotate=0")

            # ScanTailor 0.9.11.1 does not interpret --content-box in raw image pixels,
            # which causes it to crop a tiny top-left corner. Never pass raw pixel --content-box.
            if crop_disabled:
                cmd.append("--content-detection=cautious")
            else:
                cmd.append(f"--content-detection={settings.sensitivity.value}")

            if effective_color == ColorMode.NATURAL:
                cmd.append("--color-mode=color_grayscale")
            elif effective_color == ColorMode.CLEAN_PRINT:
                cmd.extend(["--color-mode=color_grayscale", "--normalize-illumination", "--white-margins"])
            else:
                cmd.extend(["--color-mode=black_and_white", "--despeckle=normal", "--white-margins"])

            cmd.extend([str(in_file), str(out_dir)])

            kwargs: dict = {
                "capture_output": True,
                "text": True,
                "timeout": 45,
                "cwd": str(exe_path.parent),
            }
            if sys.platform == "win32":
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                si = subprocess.STARTUPINFO()
                si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                kwargs["startupinfo"] = si

            proc = subprocess.run(cmd, **kwargs)
            if proc.returncode != 0:
                stderr_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                raise RuntimeError(f"ScanTailor вернул код {proc.returncode}: {stderr_tail}")

            out_tiffs = sorted(out_dir.glob("*.tif*"))
            if not out_tiffs:
                raise RuntimeError("ScanTailor не создал выходной файл")

            result = read_image(out_tiffs[0])
            if result is None:
                raise RuntimeError("Не удалось прочитать результат ScanTailor")

            in_h, in_w = work_img.shape[:2]
            out_h, out_w = result.shape[:2]
            area_ratio = (float(max(1, out_w * out_h))) / float(max(1, in_w * in_h))
            if area_ratio < 0.35:
                raise RuntimeError(
                    f"ScanTailor обрезал слишком большую область ({area_ratio * 100:.0f}% кадра)"
                )
            if crop_disabled and area_ratio < 0.75:
                raise RuntimeError(
                    f"ScanTailor сжал уже обрезанный кадр ({area_ratio * 100:.0f}% площади)"
                )

            return result, {
                "engine": "ScanTailor CLI",
                "output_count": len(out_tiffs),
            }
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
