"""Locate/extract scantailor-cli.exe and its required Qt4/libtiff DLLs into bin/scantailor/."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "bin" / "scantailor"
REQUIRED_FILES = [
    "scantailor-cli.exe",
    "QtCore4.dll",
    "QtGui4.dll",
    "QtXml4.dll",
    "libtiff.dll",
]


def _find_7z() -> str | None:
    for name in ("7z", "7z.exe", r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"):
        hit = shutil.which(name)
        if hit:
            return hit
        if Path(name).is_file():
            return name
    return None


def _copy_from_dir(src_dir: Path) -> list[str]:
    copied: list[str] = []
    if not src_dir.is_dir():
        return copied
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in REQUIRED_FILES:
        src = src_dir / fn
        dst = OUT_DIR / fn
        if src.is_file() and not dst.is_file():
            shutil.copy2(src, dst)
            copied.append(fn)
    return copied


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Try copying CLI + DLLs from project root or an existing ScanTailor installation
    search_dirs = [
        ROOT,
        ROOT / "installers",
        Path(r"C:\Program Files\Scan Tailor"),
        Path(r"C:\Program Files (x86)\Scan Tailor"),
        Path(r"C:\Program Files\ScanTailor"),
        Path(r"C:\Program Files\ScanTailor Advanced"),
    ]
    for sd in search_dirs:
        copied = _copy_from_dir(sd)
        if copied:
            print(f"Copied from {sd}: {', '.join(copied)}")

    # 2. If still missing DLLs, try extracting from installer with 7-Zip
    missing = [fn for fn in REQUIRED_FILES if not (OUT_DIR / fn).is_file()]
    if missing:
        installer_candidates = [
            ROOT / "scantailor-0.9.11.1-64bit-install.exe",
            ROOT / "installers" / "scantailor-0.9.11.1-64bit-install.exe",
        ]
        installer = next((p for p in installer_candidates if p.is_file()), None)
        seven_z = _find_7z()
        if installer is not None and seven_z:
            print(f"Extracting {installer.name} using {seven_z} ...")
            with tempfile.TemporaryDirectory(prefix="st_ext_") as td:
                subprocess.run([seven_z, "x", "-y", str(installer), f"-o{td}"], check=False)
                td_path = Path(td)
                for fn in list(missing):
                    hits = list(td_path.rglob(fn))
                    if hits:
                        shutil.copy2(hits[0], OUT_DIR / fn)
                        print(f"Extracted {fn}")

    missing = [fn for fn in REQUIRED_FILES if not (OUT_DIR / fn).is_file()]
    if missing:
        print("WARNING: Still missing ScanTailor runtime files:", ", ".join(missing))
        print("The app will still build and run using the built-in OpenCV + AI engine.")
        if sys.platform == "win32":
            print("To enable ScanTailor CLI, install ScanTailor 0.9.11.1 or copy those DLLs into:", OUT_DIR)
        return 0

    print(f"OK: All ScanTailor CLI files are ready in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
