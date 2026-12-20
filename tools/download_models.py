"""Download and SHA-256-verify local ONNX models for ArchiveScanPro."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

MODELS = [
    {
        "filename": "fastvit_sa24_h_e_bifpn_256_fp32.onnx",
        "url": "https://docsaid.org/downloads/docaligner/7f9f5a8935b2eb22/fastvit_sa24_h_e_bifpn_256_fp32.onnx",
        "sha256": "7f9f5a8935b2eb22b3ee0245d34996063f54562df390d34714af2d76928695bc",
        "description": "DocAligner FastViT-SA24 (4-corner document & trapezoid detector, ~79 MB)",
    }
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for spec in MODELS:
        dest = MODELS_DIR / spec["filename"]
        expected = spec["sha256"].lower()
        if dest.is_file():
            actual = _sha256(dest)
            if actual == expected:
                print(f"OK (already verified): {dest.name} ({dest.stat().st_size / 1048576:.1f} MB)")
                continue
            print(f"SHA-256 mismatch on existing {dest.name}, re-downloading...")
            dest.unlink()

        print(f"Downloading {spec['description']} ...")
        tmp = dest.with_suffix(".tmp")
        req = urllib.request.Request(
            spec["url"],
            headers={"User-Agent": "ArchiveScanPro/2.0"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            while True:
                chunk = resp.read(512 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total > 0 and sys.stdout.isatty():
                    pct = downloaded * 100.0 / total
                    print(f"\r  {pct:5.1f}% ({downloaded / 1048576:.1f} / {total / 1048576:.1f} MB)", end="", flush=True)
            if total > 0 and sys.stdout.isatty():
                print()

        actual = _sha256(tmp)
        if actual != expected:
            tmp.unlink(missing_ok=True)
            print(f"ERROR: SHA-256 verification failed for {dest.name}: expected {expected}, got {actual}")
            return 1
        tmp.replace(dest)
        print(f"OK (downloaded & verified): {dest.name} ({dest.stat().st_size / 1048576:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
