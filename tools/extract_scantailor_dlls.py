"""Locate/extract scantailor-cli.exe and all required Qt4/image DLLs into bin/scantailor/."""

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
    "libz.dll",
    "libpng.dll",
]


def _find_7z() -> str | None:
    for name in ("7z", "7z.exe", r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"):
        hit = shutil.which(name)
        if hit:
            return hit
        if Path(name).is_file():
            return name
    return None


def _copy_runtime_from_dir(src_dir: Path) -> list[str]:
    """Copy scantailor-cli.exe, all sibling *.dll files, and imageformats/ plugins."""
    copied: list[str] = []
    if not src_dir.is_dir():
        return copied
    cli = src_dir / "scantailor-cli.exe"
    if not cli.is_file():
        return copied

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not (OUT_DIR / cli.name).is_file():
        shutil.copy2(cli, OUT_DIR / cli.name)
        copied.append(cli.name)

    for dll in sorted(src_dir.glob("*.dll")):
        dst = OUT_DIR / dll.name
        if not dst.is_file():
            shutil.copy2(dll, dst)
            copied.append(dll.name)

    imgfmt_src = src_dir / "imageformats"
    if imgfmt_src.is_dir():
        imgfmt_dst = OUT_DIR / "imageformats"
        imgfmt_dst.mkdir(parents=True, exist_ok=True)
        for dll in sorted(imgfmt_src.glob("*.dll")):
            dst = imgfmt_dst / dll.name
            if not dst.is_file():
                shutil.copy2(dll, dst)
                copied.append(f"imageformats/{dll.name}")
    return copied


def _verify_cli_runs() -> bool:
    cli = OUT_DIR / "scantailor-cli.exe"
    if sys.platform != "win32" or not cli.is_file():
        return True
    try:
        proc = subprocess.run([str(cli), "--help"], capture_output=True, text=True, timeout=10, cwd=str(OUT_DIR))
        out = (proc.stdout or "") + (proc.stderr or "")
        ok = "Scan Tailor" in out
        if ok:
            print("OK: scantailor-cli.exe --help executed cleanly")
        else:
            print(f"WARNING: scantailor-cli.exe returned code {proc.returncode}, output: {out[:200]}")
        return ok
    except Exception as exc:
        print(f"WARNING: Failed to execute scantailor-cli.exe: {exc}")
        return False


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Try copying CLI + all DLLs from project root or an existing ScanTailor installation
    search_dirs = [
        ROOT,
        ROOT / "installers",
        Path(r"C:\Program Files\Scan Tailor"),
        Path(r"C:\Program Files (x86)\Scan Tailor"),
        Path(r"C:\Program Files\ScanTailor"),
        Path(r"C:\Program Files\ScanTailor Advanced"),
    ]
    for sd in search_dirs:
        copied = _copy_runtime_from_dir(sd)
        if copied:
            print(f"Copied from {sd}: {', '.join(copied)}")

    # 2. If still missing files, try extracting from installer with 7-Zip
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
                cli_hits = list(td_path.rglob("scantailor-cli.exe"))
                if cli_hits:
                    copied = _copy_runtime_from_dir(cli_hits[0].parent)
                    if copied:
                        print(f"Extracted: {', '.join(copied)}")

    missing = [fn for fn in REQUIRED_FILES if not (OUT_DIR / fn).is_file()]
    if missing:
        print("WARNING: Still missing ScanTailor runtime files:", ", ".join(missing))
        print("The app will still build and run using the built-in OpenCV + AI engine.")
        if sys.platform == "win32":
            print("To enable ScanTailor CLI, install ScanTailor 0.9.11.1 or copy those DLLs into:", OUT_DIR)
        return 0

    _verify_cli_runs()
    print(f"OK: All ScanTailor CLI files are ready in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
