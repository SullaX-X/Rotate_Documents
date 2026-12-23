from __future__ import annotations

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.config import AppSettings, CHECKPOINT_FILENAME, SUPPORTED_IMAGE_EXTS, natural_sort_key
from app.engine.io_utils import ensure_output_path
from app.engine.pdf_exporter import export_per_folder_pdfs
from app.engine.pipeline import DocumentPipeline
from app.models import DocStatus, DocumentRecord

logger = logging.getLogger(__name__)


def discover_image_files(folder: str | os.PathLike[str]) -> list[str]:
    """Recursively find all supported image files in folder using natural sort."""
    root = Path(folder)
    if not root.is_dir():
        return []
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in sorted(dirnames, key=natural_sort_key) if not d.startswith(".")]
        for fn in filenames:
            if fn.startswith(".~tmp_"):
                continue
            p = Path(dirpath) / fn
            if p.suffix.lower() in SUPPORTED_IMAGE_EXTS:
                found.append(p)
    found.sort(key=lambda p: natural_sort_key(p.relative_to(root)))
    return [str(p) for p in found]


class BatchCheckpointStore:
    """Append-safe JSONL checkpoint store for resuming 50,000+ document batches."""

    def __init__(self, output_dir: str | os.PathLike[str]) -> None:
        self.output_dir = Path(output_dir)
        self.path = self.output_dir / CHECKPOINT_FILENAME
        self._lock = threading.Lock()

    def exists(self) -> bool:
        return self.path.is_file()

    def load(self) -> dict[str, DocumentRecord]:
        records: dict[str, DocumentRecord] = {}
        if not self.path.is_file():
            return records
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        rec = DocumentRecord.from_dict(data)
                        if rec.input_path:
                            records[os.path.normcase(os.path.normpath(rec.input_path))] = rec
                    except Exception:
                        continue
        except Exception as exc:
            logger.warning("Failed to read checkpoint %s: %s", self.path, exc)
        return records

    def append(self, record: DocumentRecord) -> None:
        line = json.dumps(record.to_dict(), ensure_ascii=False)
        with self._lock:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def save_all(self, records: list[DocumentRecord]) -> None:
        with self._lock:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            tmp.replace(self.path)

    def clear(self) -> None:
        with self._lock:
            if self.path.is_file():
                try:
                    self.path.unlink()
                except Exception:
                    pass


@dataclass
class BatchProgress:
    done: int
    total: int
    ok: int
    review: int
    errors: int
    skipped_resume: int
    pages_per_sec: float
    eta_sec: float
    latest_record: DocumentRecord | None = None
    phase: str = "processing"  # "processing" | "pdf" | "done" | "cancelled"
    message: str = ""


class BatchProcessor:
    """Multithreaded archival batch processor with pause, cancel, and JSONL checkpoint resume."""

    def __init__(self, pipeline: DocumentPipeline | None = None) -> None:
        self.pipeline = pipeline or DocumentPipeline()
        self._pause_event = threading.Event()
        self._pause_event.set()  # set == running
        self._cancel_flag = threading.Event()

    def pause(self) -> None:
        self._pause_event.clear()

    def resume(self) -> None:
        self._pause_event.set()

    @property
    def is_paused(self) -> bool:
        return not self._pause_event.is_set()

    def cancel(self) -> None:
        self._cancel_flag.set()
        self._pause_event.set()

    def run(
        self,
        records: list[DocumentRecord],
        settings: AppSettings,
        output_dir: str,
        input_root: str | None = None,
        resume_from_checkpoint: bool = True,
        progress_cb: Callable[[BatchProgress], None] | None = None,
    ) -> BatchProgress:
        self._cancel_flag.clear()
        self._pause_event.set()

        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        store = BatchCheckpointStore(out_root)

        done_count = 0
        ok_count = 0
        review_count = 0
        error_count = 0
        skipped_resume = 0

        to_process: list[DocumentRecord] = []
        for rec in records:
            if not rec.output_path:
                rel, out_path = ensure_output_path(
                    rec.input_path,
                    input_root,
                    output_dir,
                    settings.output_format,
                    preserve_structure=settings.preserve_folder_structure,
                )
                rec.rel_path = rel
                rec.output_path = out_path

            # Resume skip if already successfully processed, not edited, and output file exists
            if (
                resume_from_checkpoint
                and not rec.dirty
                and rec.status in (DocStatus.OK, DocStatus.APPROVED)
                and Path(rec.output_path).is_file()
            ):
                done_count += 1
                ok_count += 1
                skipped_resume += 1
                continue

            to_process.append(rec)

        total = len(records)
        start_time = time.perf_counter()
        processed_now = 0

        def make_progress(latest: DocumentRecord | None, phase: str = "processing", msg: str = "") -> BatchProgress:
            elapsed = max(0.001, time.perf_counter() - start_time)
            pps = processed_now / elapsed if processed_now > 0 else 0.0
            remaining = max(0, total - done_count)
            eta = remaining / pps if pps > 0.05 else 0.0
            return BatchProgress(
                done=done_count,
                total=total,
                ok=ok_count,
                review=review_count,
                errors=error_count,
                skipped_resume=skipped_resume,
                pages_per_sec=pps,
                eta_sec=eta,
                latest_record=latest,
                phase=phase,
                message=msg,
            )

        if progress_cb and skipped_resume > 0:
            progress_cb(make_progress(None, msg=f"Возобновлено: пропущено {skipped_resume} готовых файлов"))

        def worker(rec: DocumentRecord) -> DocumentRecord:
            # Wait if paused
            while not self._pause_event.is_set():
                if self._cancel_flag.is_set():
                    return rec
                time.sleep(0.1)
            if self._cancel_flag.is_set():
                return rec
            try:
                self.pipeline.process_file(rec, settings, save_output=True, force_preview_fast=False)
            except Exception as exc:
                rec.status = DocStatus.ERROR
                rec.error_message = str(exc)
            return rec

        max_workers = max(1, min(int(settings.max_workers), 16))
        if to_process:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(worker, rec): rec for rec in to_process}
                for fut in as_completed(futures):
                    rec = fut.result()
                    if self._cancel_flag.is_set() and rec.status == DocStatus.PENDING:
                        continue
                    done_count += 1
                    processed_now += 1
                    if rec.status in (DocStatus.OK, DocStatus.APPROVED):
                        ok_count += 1
                    elif rec.status == DocStatus.NEEDS_REVIEW:
                        review_count += 1
                    elif rec.status == DocStatus.ERROR:
                        error_count += 1
                    store.append(rec)
                    if progress_cb:
                        progress_cb(make_progress(rec))

        if self._cancel_flag.is_set():
            final = make_progress(None, phase="cancelled", msg="Обработка остановлена. Прогресс сохранён.")
            if progress_cb:
                progress_cb(final)
            return final

        if settings.auto_pdf_per_folder:
            if progress_cb:
                progress_cb(make_progress(None, phase="pdf", msg="Сборка PDF по папкам..."))
            try:
                pdfs = export_per_folder_pdfs(output_dir, jpeg_quality=settings.jpeg_quality)
                msg = f"Готово! Создано PDF: {len(pdfs)}"
            except Exception as exc:
                logger.exception("Auto PDF export failed: %s", exc)
                msg = f"Обработка завершена, но ошибка сборки PDF: {exc}"
        else:
            msg = "Пакетная обработка завершена"

        final = make_progress(None, phase="done", msg=msg)
        if progress_cb:
            progress_cb(final)
        return final
