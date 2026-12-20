from __future__ import annotations

from PySide6.QtCore import QObject, Signal, Slot

from app.config import AppSettings
from app.engine.batch_runner import BatchProcessor, BatchProgress
from app.engine.pdf_exporter import export_images_to_pdf, export_per_folder_pdfs
from app.engine.pipeline import DocumentPipeline, PreviewResult
from app.models import DocumentRecord


class PreviewTask(QObject):
    """Runs single-page processing/preview off the GUI thread."""

    finished = Signal(int, object)  # (seq_id, PreviewResult)
    failed = Signal(int, str)

    def __init__(
        self,
        seq_id: int,
        pipeline: DocumentPipeline,
        record: DocumentRecord,
        settings: AppSettings,
        save_output: bool = False,
        force_fast: bool = True,
        cached_source_bgr=None,
    ) -> None:
        super().__init__()
        self.seq_id = seq_id
        self.pipeline = pipeline
        self.record = record
        self.settings = settings
        self.save_output = save_output
        self.force_fast = force_fast
        self.cached_source_bgr = cached_source_bgr

    @Slot()
    def run(self) -> None:
        try:
            res: PreviewResult = self.pipeline.process_file(
                self.record,
                self.settings,
                save_output=self.save_output,
                force_preview_fast=self.force_fast,
                cached_source_bgr=self.cached_source_bgr,
            )
            self.finished.emit(self.seq_id, res)
        except Exception as exc:
            self.failed.emit(self.seq_id, str(exc))


class BatchWorker(QObject):
    """Runs BatchProcessor inside a QThread and emits progress/completion signals."""

    progress = Signal(object)  # BatchProgress
    finished = Signal(object)  # BatchProgress
    failed = Signal(str)

    def __init__(
        self,
        processor: BatchProcessor,
        records: list[DocumentRecord],
        settings: AppSettings,
        output_dir: str,
        input_root: str | None,
        resume_from_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.processor = processor
        self.records = records
        self.settings = settings
        self.output_dir = output_dir
        self.input_root = input_root
        self.resume_from_checkpoint = resume_from_checkpoint

    @Slot()
    def run(self) -> None:
        try:
            result: BatchProgress = self.processor.run(
                records=self.records,
                settings=self.settings,
                output_dir=self.output_dir,
                input_root=self.input_root,
                resume_from_checkpoint=self.resume_from_checkpoint,
                progress_cb=lambda prog: self.progress.emit(prog),
            )
            self.finished.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class PdfWorker(QObject):
    """Builds single or per-folder PDFs off the GUI thread."""

    progress = Signal(int, int, str)
    finished = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        mode: str,  # "single" | "per_folder"
        image_paths: list[str] | None = None,
        pdf_path: str = "",
        output_root: str = "",
        jpeg_quality: int = 90,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.image_paths = image_paths or []
        self.pdf_path = pdf_path
        self.output_root = output_root
        self.jpeg_quality = jpeg_quality

    @Slot()
    def run(self) -> None:
        try:
            if self.mode == "single":
                count = export_images_to_pdf(
                    self.image_paths,
                    self.pdf_path,
                    jpeg_quality=self.jpeg_quality,
                )
                self.finished.emit(f"PDF собран ({count} стр.):\n{self.pdf_path}")
            else:
                created = export_per_folder_pdfs(
                    self.output_root,
                    jpeg_quality=self.jpeg_quality,
                    progress_cb=lambda i, t, p: self.progress.emit(i, t, p),
                )
                if not created:
                    self.finished.emit("В папке вывода не найдено готовых изображений для сборки PDF.")
                else:
                    self.finished.emit(f"Создано PDF-файлов по делам: {len(created)}\nПапка: {self.output_root}")
        except Exception as exc:
            self.failed.emit(str(exc))
