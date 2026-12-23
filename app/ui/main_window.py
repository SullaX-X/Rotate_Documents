from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtGui import QAction, QColor, QDragEnterEvent, QDropEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app import APP_NAME, APP_VERSION
from app.config import (
    AppSettings,
    ColorMode,
    ContentSensitivity,
    EngineMode,
    LAYOUT_MODES,
    OutputFormat,
    SUPPORTED_IMAGE_EXTS,
    load_settings,
    natural_sort_key,
    save_settings,
)
from app.engine.batch_runner import (
    BatchCheckpointStore,
    BatchProcessor,
    BatchProgress,
    discover_image_files,
)
from app.engine.docaligner_ai import (
    full_page_quad_norm,
    quad_norm_to_px,
    warp_perspective_quad,
)
from app.engine.io_utils import ensure_output_path, read_image, rotate_90_cw
from app.engine.pipeline import DocumentPipeline, PreviewResult
from app.models import DocStatus, DocumentRecord
from app.ui.interactive_canvas import DualPreviewWidget
from app.ui.theme import get_stylesheet
from app.ui.workers import BatchWorker, PdfWorker, PreviewTask

logger = logging.getLogger(__name__)


def _format_eta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}с"
    m, s = divmod(sec, 60)
    if m < 60:
        return f"{m}м {s:02d}с"
    h, m = divmod(m, 60)
    return f"{h}ч {m:02d}м"


def _status_badge(status: DocStatus) -> tuple[str, str]:
    return {
        DocStatus.PENDING: ("•", "#8E99AB"),
        DocStatus.OK: ("✔", "#34D399"),
        DocStatus.APPROVED: ("★", "#60A5FA"),
        DocStatus.NEEDS_REVIEW: ("⚠", "#FBBF24"),
        DocStatus.SKIPPED: ("↷", "#94A3B8"),
        DocStatus.ERROR: ("✖", "#F87171"),
    }.get(status, ("•", "#8E99AB"))


class MainWindow(QMainWindow):
    def __init__(self, settings: AppSettings | None = None) -> None:
        super().__init__()
        self.settings = settings or load_settings()
        self.pipeline = DocumentPipeline()

        self.input_root: str | None = None
        self.output_dir: str = self.settings.last_output_dir or str(Path.cwd() / "готовые_документы")
        self.records: list[DocumentRecord] = []
        self._record_idx_by_normpath: dict[str, int] = {}
        self._active_filter: str = "all"  # "all" | "review" | "ok" | "error"
        self._current_record_idx: int = -1

        # Cached image state for instant manual slider/crop previews
        self._cached_source_path: str = ""
        self._cached_source_bgr: np.ndarray | None = None
        self._cached_aligned_bgr: np.ndarray | None = None
        self._preview_seq: int = 0
        self._active_preview_threads: set[QThread] = set()
        self._preview_thread: QThread | None = None
        self._preview_worker: PreviewTask | None = None
        self._preview_debounce = QTimer(self)
        self._preview_debounce.setSingleShot(True)
        self._preview_debounce.setInterval(90)
        self._preview_debounce.timeout.connect(self._run_preview_now)

        # Batch state
        self._batch_processor: BatchProcessor | None = None
        self._batch_thread: QThread | None = None
        self._batch_worker: BatchWorker | None = None
        self._is_batch_running: bool = False
        self._finish_after_batch: bool = False
        self._open_folder_after_pdf: bool = False
        self._counts_dirty_timer = QTimer(self)
        self._counts_dirty_timer.setSingleShot(True)
        self._counts_dirty_timer.setInterval(250)
        self._counts_dirty_timer.timeout.connect(self._refresh_filter_counts)

        # PDF state
        self._pdf_thread: QThread | None = None
        self._pdf_worker: PdfWorker | None = None

        # Explicit settings dirty tracking (never auto-save silently)
        self._saved_settings_snapshot: dict = self._settings_snapshot(self.settings)
        self._settings_dirty: bool = False

        self._updating_controls: bool = False

        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION} — Умная обработка архивных документов")
        self.resize(1420, 880)
        self.setMinimumSize(1120, 720)
        self.setAcceptDrops(True)

        self._build_ui()
        self._apply_theme(self.settings.theme)
        self._sync_controls_from_settings()
        self._refresh_engine_pill()
        self._setup_shortcuts()

    # ---------------- UI Construction ----------------

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("rootWidget")
        self.setCentralWidget(root)

        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_top_bar())

        center_wrap = QWidget()
        center_layout = QHBoxLayout(center_wrap)
        center_layout.setContentsMargins(10, 10, 10, 8)
        center_layout.setSpacing(8)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.addWidget(self._build_left_panel())
        self.main_splitter.addWidget(self._build_center_panel())
        self.main_splitter.addWidget(self._build_right_panel())
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setStretchFactor(2, 0)
        self.main_splitter.setSizes([290, 755, 375])

        center_layout.addWidget(self.main_splitter)
        outer.addWidget(center_wrap, 1)

        outer.addWidget(self._build_status_bar())

    def _build_top_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("topBar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(8)

        title = QLabel(APP_NAME)
        title.setObjectName("appTitle")
        lay.addWidget(title)

        lay.addSpacing(8)

        self.btn_open_folder = QPushButton("Открыть")
        self.btn_open_folder.setStyleSheet("padding: 6px 10px;")
        self.btn_open_folder.setToolTip("Открыть папку со сканами (или перетащите её прямо в окно)")
        self.btn_open_folder.clicked.connect(self.action_open_folder)
        lay.addWidget(self.btn_open_folder)

        self.btn_batch_start = QPushButton("▶ Обработать всё")
        self.btn_batch_start.setObjectName("primaryBtn")
        self.btn_batch_start.setStyleSheet("padding: 6px 11px;")
        self.btn_batch_start.clicked.connect(self.action_start_batch)
        lay.addWidget(self.btn_batch_start)

        self.btn_batch_pause = QPushButton("Пауза")
        self.btn_batch_pause.setObjectName("warningBtn")
        self.btn_batch_pause.setVisible(False)
        self.btn_batch_pause.clicked.connect(self.action_toggle_pause)
        lay.addWidget(self.btn_batch_pause)

        self.btn_batch_stop = QPushButton("Стоп")
        self.btn_batch_stop.setObjectName("dangerBtn")
        self.btn_batch_stop.setVisible(False)
        self.btn_batch_stop.clicked.connect(self.action_stop_batch)
        lay.addWidget(self.btn_batch_stop)

        self.btn_reset_all = QPushButton("↺ Сбросить всё")
        self.btn_reset_all.setStyleSheet("padding: 6px 10px;")
        self.btn_reset_all.setToolTip("Сбросить все ручные правки, статусы и сохранённый прогресс")
        self.btn_reset_all.clicked.connect(self.action_reset_all)
        lay.addWidget(self.btn_reset_all)

        self.btn_pdf = QPushButton("PDF ▾")
        self.btn_pdf.setStyleSheet("padding: 6px 10px;")
        self.btn_pdf.setToolTip("Собрать PDF из обработанных страниц")
        pdf_menu = QMenu(self)
        act_pdf_all = QAction("Текущий список в 1 PDF…", self)
        act_pdf_all.triggered.connect(self.action_export_single_pdf)
        act_pdf_folders = QAction("По 1 PDF на каждую папку-дело", self)
        act_pdf_folders.triggered.connect(self.action_export_folder_pdfs)
        pdf_menu.addAction(act_pdf_all)
        pdf_menu.addAction(act_pdf_folders)
        self.btn_pdf.setMenu(pdf_menu)
        lay.addWidget(self.btn_pdf)

        self.btn_reveal_out = QPushButton("Вывод")
        self.btn_reveal_out.setStyleSheet("padding: 6px 10px;")
        self.btn_reveal_out.setToolTip(self.output_dir)
        self.btn_reveal_out.clicked.connect(self.action_open_output_dir)
        lay.addWidget(self.btn_reveal_out)

        self.btn_finish_case = QPushButton("✔ Завершить дело")
        self.btn_finish_case.setObjectName("successBtn")
        self.btn_finish_case.setStyleSheet("padding: 6px 11px;")
        self.btn_finish_case.setToolTip("Очистить временный JSON-прогресс и открыть папку с готовыми документами")
        self.btn_finish_case.clicked.connect(lambda: self.action_finish_case(interactive=True))
        lay.addWidget(self.btn_finish_case)

        lay.addStretch(1)

        self.lbl_engine_pill = QLabel("Проверка движка…")
        self.lbl_engine_pill.setObjectName("enginePillFallback")
        lay.addWidget(self.lbl_engine_pill)

        self.btn_theme = QPushButton("Светлая" if self.settings.theme == "dark" else "Тёмная")
        self.btn_theme.setToolTip("Переключить тему оформления")
        self.btn_theme.clicked.connect(self.action_toggle_theme)
        lay.addWidget(self.btn_theme)

        return bar

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("leftPanel")
        panel.setMinimumWidth(280)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        lbl_head = QLabel("Очередь документов")
        lbl_head.setStyleSheet("font-weight: 700; font-size: 13px;")
        lay.addWidget(lbl_head)

        self.txt_search = QLineEdit()
        self.txt_search.setPlaceholderText("Поиск по имени файла…")
        self.txt_search.setClearButtonEnabled(True)
        self.txt_search.textChanged.connect(self._rebuild_doc_list)
        lay.addWidget(self.txt_search)

        tabs_row = QHBoxLayout()
        tabs_row.setSpacing(3)
        self.btn_flt_all = QPushButton("Все (0)")
        self.btn_flt_review = QPushButton("Пров. (0)")
        self.btn_flt_ok = QPushButton("Ок (0)")
        self.btn_flt_err = QPushButton("Ош. (0)")

        for btn, key in (
            (self.btn_flt_all, "all"),
            (self.btn_flt_review, "review"),
            (self.btn_flt_ok, "ok"),
            (self.btn_flt_err, "error"),
        ):
            btn.setObjectName("tabBtn")
            btn.setCheckable(True)
            btn.setStyleSheet("padding: 4px 5px; font-size: 11px;")
            btn.clicked.connect(lambda _chk=False, k=key: self._set_filter(k))
            tabs_row.addWidget(btn)
        self.btn_flt_all.setChecked(True)
        lay.addLayout(tabs_row)

        self.list_docs = QListWidget()
        self.list_docs.currentItemChanged.connect(self._on_list_selection_changed)
        lay.addWidget(self.list_docs, 1)

        self.lbl_paths_hint = QLabel(f"Вывод: {self.output_dir}")
        self.lbl_paths_hint.setObjectName("sectionHint")
        self.lbl_paths_hint.setWordWrap(True)
        lay.addWidget(self.lbl_paths_hint)

        return panel

    def _build_center_panel(self) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        self.review_banner = QFrame()
        self.review_banner.setObjectName("reviewBanner")
        self.review_banner.setVisible(False)
        rb_lay = QHBoxLayout(self.review_banner)
        rb_lay.setContentsMargins(10, 6, 10, 6)
        self.lbl_review_banner = QLabel("")
        self.lbl_review_banner.setObjectName("reviewBannerText")
        self.lbl_review_banner.setWordWrap(True)
        rb_lay.addWidget(self.lbl_review_banner, 1)

        self.btn_quick_approve = QPushButton("Всё верно — одобрить")
        self.btn_quick_approve.setObjectName("successBtn")
        self.btn_quick_approve.clicked.connect(self.action_save_and_next)
        rb_lay.addWidget(self.btn_quick_approve)
        lay.addWidget(self.review_banner)

        self.preview_widget = DualPreviewWidget()
        self.preview_widget.quadChanged.connect(self._on_canvas_quad_changed)
        self.preview_widget.quadCommitted.connect(self._on_canvas_quad_committed)
        lay.addWidget(self.preview_widget, 1)

        return panel

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("rightPanel")
        panel.setMinimumWidth(368)
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(8)

        self.right_scroll = QScrollArea()
        self.right_scroll.setWidgetResizable(True)
        self.right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        clay = QVBoxLayout(content)
        clay.setContentsMargins(2, 0, 14, 4)
        clay.setSpacing(8)

        # Group 1: Simple everyday settings (calm, minimal)
        grp_basic = QGroupBox("Основные настройки")
        bform = QFormLayout(grp_basic)
        bform.setSpacing(8)
        bform.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)

        self.cmb_color = QComboBox()
        for cm in ColorMode:
            self.cmb_color.addItem(cm.label, cm.value)
        self.cmb_color.currentIndexChanged.connect(self._on_setting_changed)
        bform.addRow("Цвет / фон:", self.cmb_color)

        gc_row = QHBoxLayout()
        gc_row.setSpacing(6)
        self.slider_global_contrast = QSlider(Qt.Orientation.Horizontal)
        self.slider_global_contrast.setRange(-50, 100)
        self.slider_global_contrast.setValue(0)
        self.slider_global_contrast.setToolTip("Общий контраст для всех страниц (-50%…+100%)")
        self.slider_global_contrast.valueChanged.connect(self._on_global_contrast_changed)
        self.lbl_global_contrast = QLabel("0%")
        self.lbl_global_contrast.setFixedWidth(48)
        self.lbl_global_contrast.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        gc_row.addWidget(self.slider_global_contrast, 1)
        gc_row.addWidget(self.lbl_global_contrast)
        bform.addRow("Контраст:", gc_row)

        self.chk_ai = QCheckBox("Автоповорот (локальный ИИ)")
        self.chk_ai.toggled.connect(self._on_setting_changed)
        bform.addRow(self.chk_ai)

        self.chk_sheet_extract = QCheckBox("Автообрезка ИИ (трапеция + корешок)")
        self.chk_sheet_extract.setToolTip("Локальная нейросеть находит 4 угла листа (в т.ч. трапеции), крышку сканера и корешок папки")
        self.chk_sheet_extract.toggled.connect(self._on_setting_changed)
        bform.addRow(self.chk_sheet_extract)

        clay.addWidget(grp_basic)

        # Group 2: Manual page overrides
        grp_man = QGroupBox("Правка страницы")
        mlay = QVBoxLayout(grp_man)
        mlay.setSpacing(7)

        rot_row = QHBoxLayout()
        rot_row.setSpacing(5)
        self.btn_rot_ccw = QPushButton("↺ -90°")
        self.btn_rot_ccw.setStyleSheet("padding: 6px 6px;")
        self.btn_rot_ccw.setToolTip("Повернуть влево (Q)")
        self.btn_rot_ccw.clicked.connect(lambda: self.action_rotate_step(-90))
        self.btn_rot_cw = QPushButton("↻ +90°")
        self.btn_rot_cw.setStyleSheet("padding: 6px 6px;")
        self.btn_rot_cw.setToolTip("Повернуть вправо (E)")
        self.btn_rot_cw.clicked.connect(lambda: self.action_rotate_step(90))
        self.btn_rot_180 = QPushButton("180°")
        self.btn_rot_180.setStyleSheet("padding: 6px 6px;")
        self.btn_rot_180.setToolTip("Перевернуть (R)")
        self.btn_rot_180.clicked.connect(lambda: self.action_rotate_step(180))
        rot_row.addWidget(self.btn_rot_ccw)
        rot_row.addWidget(self.btn_rot_cw)
        rot_row.addWidget(self.btn_rot_180)
        mlay.addLayout(rot_row)

        angle_hdr = QHBoxLayout()
        angle_hdr.setSpacing(5)
        angle_hdr.addWidget(QLabel("Угол:"))
        self.spin_angle = QDoubleSpinBox()
        self.spin_angle.setRange(-25.0, 25.0)
        self.spin_angle.setSingleStep(0.1)
        self.spin_angle.setDecimals(1)
        self.spin_angle.setSuffix("°")
        self.spin_angle.valueChanged.connect(self._on_angle_spin_changed)
        angle_hdr.addWidget(self.spin_angle, 1)
        self.btn_auto_angle = QPushButton("Авто")
        self.btn_auto_angle.setStyleSheet("padding: 5px 10px;")
        self.btn_auto_angle.clicked.connect(self.action_reset_angle_auto)
        angle_hdr.addWidget(self.btn_auto_angle)
        mlay.addLayout(angle_hdr)

        self.slider_angle = QSlider(Qt.Orientation.Horizontal)
        self.slider_angle.setRange(-250, 250)  # tenths of a degree
        self.slider_angle.valueChanged.connect(self._on_angle_slider_changed)
        mlay.addWidget(self.slider_angle)

        contrast_hdr = QHBoxLayout()
        contrast_hdr.setSpacing(5)
        contrast_hdr.addWidget(QLabel("Контраст:"))
        self.spin_contrast = QSpinBox()
        self.spin_contrast.setRange(-50, 100)
        self.spin_contrast.setSingleStep(5)
        self.spin_contrast.setSuffix(" %")
        self.spin_contrast.setToolTip("Контраст только для текущей страницы")
        self.spin_contrast.valueChanged.connect(self._on_contrast_spin_changed)
        contrast_hdr.addWidget(self.spin_contrast, 1)
        self.btn_reset_contrast = QPushButton("Авто")
        self.btn_reset_contrast.setStyleSheet("padding: 5px 10px;")
        self.btn_reset_contrast.setToolTip("Вернуть общий контраст для этой страницы")
        self.btn_reset_contrast.clicked.connect(self.action_reset_contrast_auto)
        contrast_hdr.addWidget(self.btn_reset_contrast)
        mlay.addLayout(contrast_hdr)

        self.slider_contrast = QSlider(Qt.Orientation.Horizontal)
        self.slider_contrast.setRange(-50, 100)
        self.slider_contrast.valueChanged.connect(self._on_contrast_slider_changed)
        mlay.addWidget(self.slider_contrast)

        crop_row = QHBoxLayout()
        crop_row.setSpacing(5)
        self.btn_auto_crop = QPushButton("Авто-рамка")
        self.btn_auto_crop.setStyleSheet("padding: 6px 6px;")
        self.btn_auto_crop.clicked.connect(self.action_auto_crop)
        self.btn_full_page = QPushButton("Вся стр.")
        self.btn_full_page.setStyleSheet("padding: 6px 6px;")
        self.btn_full_page.setToolTip("Оставить всю исходную страницу без обрезки")
        self.btn_full_page.clicked.connect(self.action_full_page)
        self.btn_reset_page = QPushButton("Сброс")
        self.btn_reset_page.setStyleSheet("padding: 6px 6px;")
        self.btn_reset_page.setToolTip("Сбросить все ручные правки текущей страницы")
        self.btn_reset_page.clicked.connect(self.action_reset_overrides)
        crop_row.addWidget(self.btn_auto_crop)
        crop_row.addWidget(self.btn_full_page)
        crop_row.addWidget(self.btn_reset_page)
        mlay.addLayout(crop_row)

        self.lbl_page_info = QLabel("Файл не выбран")
        self.lbl_page_info.setObjectName("sectionHint")
        self.lbl_page_info.setWordWrap(True)
        mlay.addWidget(self.lbl_page_info)

        clay.addWidget(grp_man)

        # Group 3: Collapsible advanced settings (collapsed by default so UI stays clean)
        self.btn_toggle_adv = QPushButton("▸ Расширенные настройки")
        self.btn_toggle_adv.setObjectName("collapseBtn")
        self.btn_toggle_adv.setCheckable(True)
        self.btn_toggle_adv.setChecked(False)
        self.btn_toggle_adv.toggled.connect(self._on_toggle_advanced)
        clay.addWidget(self.btn_toggle_adv)

        self.adv_panel = QGroupBox("")
        self.adv_panel.setVisible(False)
        adv_outer = QVBoxLayout(self.adv_panel)
        adv_outer.setSpacing(8)
        form = QFormLayout()
        form.setSpacing(7)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)

        self.cmb_engine = QComboBox()
        for em in EngineMode:
            self.cmb_engine.addItem(em.label, em.value)
        self.cmb_engine.currentIndexChanged.connect(self._on_setting_changed)
        form.addRow("Движок:", self.cmb_engine)

        self.cmb_sensitivity = QComboBox()
        for cs in ContentSensitivity:
            self.cmb_sensitivity.addItem(cs.label, cs.value)
        self.cmb_sensitivity.currentIndexChanged.connect(self._on_setting_changed)
        form.addRow("Обрезка:", self.cmb_sensitivity)

        self.cmb_layout = QComboBox()
        for val, lbl in LAYOUT_MODES:
            self.cmb_layout.addItem(lbl, val)
        self.cmb_layout.currentIndexChanged.connect(self._on_setting_changed)
        form.addRow("Разметка:", self.cmb_layout)

        self.spin_margins = QDoubleSpinBox()
        self.spin_margins.setRange(0.0, 25.0)
        self.spin_margins.setSingleStep(0.5)
        self.spin_margins.setSuffix(" мм")
        self.spin_margins.valueChanged.connect(self._on_setting_changed)
        form.addRow("Поля:", self.spin_margins)

        self.cmb_format = QComboBox()
        for fmt in OutputFormat:
            self.cmb_format.addItem(fmt.label, fmt.value)
        self.cmb_format.currentIndexChanged.connect(self._on_setting_changed)
        form.addRow("Формат:", self.cmb_format)

        self.spin_ai_conf = QSpinBox()
        self.spin_ai_conf.setRange(40, 99)
        self.spin_ai_conf.setSuffix(" %")
        self.spin_ai_conf.setToolTip("Документы с уверенностью ИИ ниже порога попадут в «На проверку»")
        self.spin_ai_conf.valueChanged.connect(self._on_setting_changed)
        form.addRow("Порог ИИ:", self.spin_ai_conf)

        self.chk_remove_spine = QCheckBox("Убирать корешок папки")
        self.chk_remove_spine.toggled.connect(self._on_setting_changed)
        form.addRow(self.chk_remove_spine)

        self.chk_deskew = QCheckBox("Автовыравнивание наклона")
        self.chk_deskew.toggled.connect(self._on_setting_changed)
        form.addRow(self.chk_deskew)

        self.chk_crop = QCheckBox("Автообрезка пустых краёв")
        self.chk_crop.toggled.connect(self._on_setting_changed)
        form.addRow(self.chk_crop)

        self.chk_auto_pdf = QCheckBox("Авто-PDF по папкам после пакета")
        self.chk_auto_pdf.toggled.connect(self._on_setting_changed)
        form.addRow(self.chk_auto_pdf)

        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(1, 16)
        self.spin_workers.setToolTip("Количество параллельных потоков обработки")
        self.spin_workers.valueChanged.connect(self._on_setting_changed)
        form.addRow("Потоков:", self.spin_workers)

        adv_outer.addLayout(form)

        io_row = QHBoxLayout()
        self.btn_open_files = QPushButton("Отдельные файлы…")
        self.btn_open_files.clicked.connect(self.action_open_files)
        self.btn_out_dir = QPushButton("Папка вывода…")
        self.btn_out_dir.setToolTip(self.output_dir)
        self.btn_out_dir.clicked.connect(self.action_select_output_dir)
        io_row.addWidget(self.btn_open_files)
        io_row.addWidget(self.btn_out_dir)
        adv_outer.addLayout(io_row)

        self.btn_apply_st = QPushButton("Пересчитать через движок")
        self.btn_apply_st.setToolTip("Принудительно обновить результат выбранным движком (вкл. ScanTailor CLI)")
        self.btn_apply_st.clicked.connect(lambda: self._schedule_preview(delay_ms=0, force_fast=False))
        adv_outer.addWidget(self.btn_apply_st)

        st_row = QHBoxLayout()
        st_row.addWidget(QLabel("ScanTailor:"))
        self.txt_st_path = QLineEdit()
        self.txt_st_path.setPlaceholderText("Автопоиск…")
        self.txt_st_path.editingFinished.connect(self._on_st_path_edited)
        btn_st_browse = QPushButton("…")
        btn_st_browse.setFixedWidth(32)
        btn_st_browse.clicked.connect(self.action_browse_scantailor)
        st_row.addWidget(self.txt_st_path, 1)
        st_row.addWidget(btn_st_browse)
        adv_outer.addLayout(st_row)

        settings_btn_row = QHBoxLayout()
        settings_btn_row.setSpacing(6)
        self.btn_save_settings = QPushButton("💾 Сохранить настройки")
        self.btn_save_settings.setToolTip("Сохранить текущие параметры как настройки по умолчанию")
        self.btn_save_settings.clicked.connect(self.action_save_settings)
        self.btn_reset_settings = QPushButton("↺ По умолч.")
        self.btn_reset_settings.setToolTip("Сбросить настройки к заводским значениям")
        self.btn_reset_settings.clicked.connect(self.action_reset_settings)
        settings_btn_row.addWidget(self.btn_save_settings, 1)
        settings_btn_row.addWidget(self.btn_reset_settings)
        adv_outer.addLayout(settings_btn_row)

        clay.addWidget(self.adv_panel)

        clay.addStretch(1)
        self.right_scroll.setWidget(content)
        outer.addWidget(self.right_scroll, 1)

        # Sticky bottom action bar
        nav_row = QHBoxLayout()
        self.btn_prev = QPushButton("← Назад")
        self.btn_prev.clicked.connect(self.action_prev_doc)
        self.btn_next = QPushButton("Вперёд →")
        self.btn_next.clicked.connect(self.action_next_doc)
        nav_row.addWidget(self.btn_prev)
        nav_row.addWidget(self.btn_next)
        outer.addLayout(nav_row)

        self.btn_save_next = QPushButton("✔ Принять и сохранить (Enter)")
        self.btn_save_next.setObjectName("successBtn")
        self.btn_save_next.clicked.connect(self.action_save_and_next)
        outer.addWidget(self.btn_save_next)

        self.btn_save_all = QPushButton("💾 Сохранить всё")
        self.btn_save_all.setToolTip("Сохранить все несохранённые и изменённые документы (с учётом ручных правок)")
        self.btn_save_all.clicked.connect(lambda: self.action_save_all(skip_confirm=False))
        outer.addWidget(self.btn_save_all)

        self.btn_skip = QPushButton("Пропустить (Space)")
        self.btn_skip.clicked.connect(self.action_skip_doc)
        outer.addWidget(self.btn_skip)

        return panel

    def _build_status_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("statusBarPanel")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(12, 6, 12, 6)
        lay.setSpacing(12)

        self.lbl_status = QLabel("Готов к работе. Откройте папку со сканами или перетащите её в окно.")
        lay.addWidget(self.lbl_status, 1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimumWidth(220)
        self.progress_bar.setMaximumWidth(320)
        self.progress_bar.setValue(0)
        lay.addWidget(self.progress_bar)

        self.lbl_counters = QLabel("Готово: 0 • Проверка: 0 • Ошибки: 0")
        self.lbl_counters.setObjectName("sectionHint")
        lay.addWidget(self.lbl_counters)

        lbl_keys = QLabel("Q/E: ±90°  •  Enter: принять  •  F: проверка  •  G: сетка")
        lbl_keys.setObjectName("sectionHint")
        lay.addWidget(lbl_keys)

        return bar

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("Q"), self, self.action_rotate_ccw_shortcut)
        QShortcut(QKeySequence("E"), self, self.action_rotate_cw_shortcut)
        QShortcut(QKeySequence("R"), self, lambda: self.action_rotate_step(180))
        QShortcut(QKeySequence("G"), self, self.preview_widget.toggle_grid)
        QShortcut(QKeySequence("F"), self, lambda: self._set_filter("review"))
        QShortcut(QKeySequence("Return"), self, self.action_save_and_next)
        QShortcut(QKeySequence("Enter"), self, self.action_save_and_next)
        QShortcut(QKeySequence("Space"), self, self.action_skip_doc)
        QShortcut(QKeySequence("Left"), self, self.action_prev_doc)
        QShortcut(QKeySequence("Right"), self, self.action_next_doc)

    def action_rotate_ccw_shortcut(self) -> None:
        if not isinstance(self.focusWidget(), QLineEdit):
            self.action_rotate_step(-90)

    def action_rotate_cw_shortcut(self) -> None:
        if not isinstance(self.focusWidget(), QLineEdit):
            self.action_rotate_step(90)

    # ---------------- Theme & Settings Sync ----------------

    @staticmethod
    def _settings_snapshot(settings: AppSettings) -> dict:
        data = settings.to_dict()
        data.pop("last_input_dir", None)
        data.pop("last_output_dir", None)
        return data

    def _refresh_settings_dirty_ui(self) -> None:
        self._settings_dirty = self._settings_snapshot(self.settings) != self._saved_settings_snapshot
        if self._settings_dirty:
            self.btn_save_settings.setText("💾 Сохранить настройки *")
            self.btn_save_settings.setObjectName("primaryBtn")
        else:
            self.btn_save_settings.setText("💾 Сохранить настройки")
            self.btn_save_settings.setObjectName("")
        self.btn_save_settings.style().unpolish(self.btn_save_settings)
        self.btn_save_settings.style().polish(self.btn_save_settings)
        expanded = self.btn_toggle_adv.isChecked()
        arrow = "▾" if expanded else "▸"
        suffix = " •" if self._settings_dirty else ""
        self.btn_toggle_adv.setText(f"{arrow} Расширенные настройки{suffix}")

    def _on_toggle_advanced(self, expanded: bool) -> None:
        self.adv_panel.setVisible(expanded)
        suffix = " •" if self._settings_dirty else ""
        self.btn_toggle_adv.setText(("▾" if expanded else "▸") + f" Расширенные настройки{suffix}")
        if expanded:
            QTimer.singleShot(30, lambda: self.right_scroll.ensureWidgetVisible(self.btn_save_settings, 0, 24))

    def _apply_theme(self, theme: str) -> None:
        self.settings.theme = "light" if theme == "light" else "dark"
        qss = get_stylesheet(self.settings.theme)
        app = QApplication.instance()
        if app is not None:
            # Applying on QApplication ensures ALL QMessageBox/QDialog/QMenu popups match theme & stay readable!
            app.setStyleSheet(qss)
        else:
            self.setStyleSheet(qss)
        self.preview_widget.set_theme(self.settings.theme)
        self.btn_theme.setText("Светлая" if self.settings.theme == "dark" else "Тёмная")

    def action_toggle_theme(self) -> None:
        new_theme = "light" if self.settings.theme == "dark" else "dark"
        self._apply_theme(new_theme)
        self._refresh_settings_dirty_ui()

    def action_save_settings(self) -> None:
        save_settings(self.settings)
        self._saved_settings_snapshot = self._settings_snapshot(self.settings)
        self._refresh_settings_dirty_ui()
        self.lbl_status.setText("Настройки сохранены.")

    def action_reset_settings(self) -> None:
        ans = QMessageBox.question(
            self,
            "Сбросить настройки",
            "Вернуть все настройки к заводским значениям по умолчанию?",
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        keep_in = self.settings.last_input_dir
        keep_out = self.settings.last_output_dir
        self.settings = AppSettings(last_input_dir=keep_in, last_output_dir=keep_out)
        self._apply_theme(self.settings.theme)
        self._sync_controls_from_settings()
        self._refresh_engine_pill()
        self._update_all_output_paths()
        self._refresh_settings_dirty_ui()
        if self._current_record() is not None and not self._is_batch_running:
            self._schedule_preview(delay_ms=0, force_fast=True)
        self.lbl_status.setText("Настройки сброшены к значениям по умолчанию (нажмите «Сохранить настройки» для записи).")

    def _sync_controls_from_settings(self) -> None:
        self._updating_controls = True
        try:
            self.cmb_engine.setCurrentIndex(max(0, self.cmb_engine.findData(self.settings.engine_mode.value)))
            self.cmb_color.setCurrentIndex(max(0, self.cmb_color.findData(self.settings.color_mode.value)))
            self.slider_global_contrast.setValue(int(self.settings.contrast))
            self.lbl_global_contrast.setText(f"{int(self.settings.contrast):+d}%" if self.settings.contrast else "0%")
            self.cmb_sensitivity.setCurrentIndex(max(0, self.cmb_sensitivity.findData(self.settings.sensitivity.value)))
            self.cmb_layout.setCurrentIndex(max(0, self.cmb_layout.findData(self.settings.layout_mode)))
            self.spin_margins.setValue(self.settings.margins_mm)
            self.cmb_format.setCurrentIndex(max(0, self.cmb_format.findData(self.settings.output_format.value)))
            self.chk_ai.setChecked(self.settings.enable_ai_orientation)
            self.chk_sheet_extract.setChecked(self.settings.enable_sheet_extract)
            self.chk_remove_spine.setChecked(self.settings.remove_folder_spine)
            self.spin_ai_conf.setValue(int(round(self.settings.ai_confidence_threshold * 100)))
            self.chk_deskew.setChecked(self.settings.enable_deskew)
            self.chk_crop.setChecked(self.settings.enable_crop)
            self.chk_auto_pdf.setChecked(self.settings.auto_pdf_per_folder)
            self.spin_workers.setValue(self.settings.max_workers)
            self.txt_st_path.setText(self.settings.scantailor_cli_path)
        finally:
            self._updating_controls = False

    def _on_global_contrast_changed(self, value: int) -> None:
        self.lbl_global_contrast.setText(f"{int(value):+d}%" if value else "0%")
        if self._updating_controls:
            return
        self.settings.contrast = int(value)
        rec = self._current_record()
        if rec is not None and rec.overrides.contrast is None:
            self._updating_controls = True
            self.spin_contrast.setValue(int(value))
            self.slider_contrast.setValue(int(value))
            self._updating_controls = False
        self._refresh_settings_dirty_ui()
        if rec is not None and not self._is_batch_running:
            self._schedule_preview(delay_ms=70, force_fast=True)

    def _on_setting_changed(self) -> None:
        if self._updating_controls:
            return
        self.settings.engine_mode = EngineMode(self.cmb_engine.currentData())
        self.settings.color_mode = ColorMode(self.cmb_color.currentData())
        self.settings.contrast = int(self.slider_global_contrast.value())
        self.settings.sensitivity = ContentSensitivity(self.cmb_sensitivity.currentData())
        self.settings.layout_mode = str(self.cmb_layout.currentData())
        self.settings.margins_mm = float(self.spin_margins.value())
        self.settings.output_format = OutputFormat(self.cmb_format.currentData())
        self.settings.enable_ai_orientation = self.chk_ai.isChecked()
        self.settings.enable_sheet_extract = self.chk_sheet_extract.isChecked()
        self.settings.remove_folder_spine = self.chk_remove_spine.isChecked()
        self.settings.ai_confidence_threshold = float(self.spin_ai_conf.value()) / 100.0
        self.settings.enable_deskew = self.chk_deskew.isChecked()
        self.settings.enable_crop = self.chk_crop.isChecked()
        self.settings.auto_pdf_per_folder = self.chk_auto_pdf.isChecked()
        self.settings.max_workers = int(self.spin_workers.value())

        self._refresh_settings_dirty_ui()
        self._refresh_engine_pill()
        self._update_all_output_paths()
        if self._current_record() is not None and not self._is_batch_running:
            self._schedule_preview(delay_ms=100, force_fast=True)

    def _on_st_path_edited(self) -> None:
        self.settings.scantailor_cli_path = self.txt_st_path.text().strip()
        self._refresh_settings_dirty_ui()
        self._refresh_engine_pill()

    def action_browse_scantailor(self) -> None:
        flt = "Исполняемые файлы (*.exe);;Все файлы (*)" if sys.platform == "win32" else "Все файлы (*)"
        path, _ = QFileDialog.getOpenFileName(self, "Укажите scantailor-cli", "", flt)
        if path:
            self.txt_st_path.setText(path)
            self._on_st_path_edited()

    def _refresh_engine_pill(self) -> None:
        text, st_ready = self.pipeline.get_engine_status(self.settings)
        self.lbl_engine_pill.setText(text)
        self.lbl_engine_pill.setObjectName("enginePillOk" if st_ready else "enginePillFallback")
        self.lbl_engine_pill.style().unpolish(self.lbl_engine_pill)
        self.lbl_engine_pill.style().polish(self.lbl_engine_pill)

    # ---------------- Drag & Drop ----------------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        if not urls:
            return
        paths = [u.toLocalFile() for u in urls if u.toLocalFile()]
        if not paths:
            return
        if len(paths) == 1 and Path(paths[0]).is_dir():
            self.load_folder(paths[0])
        else:
            collected: list[str] = []
            for p in paths:
                pp = Path(p)
                if pp.is_dir():
                    collected.extend(discover_image_files(pp))
                elif pp.is_file() and pp.suffix.lower() in SUPPORTED_IMAGE_EXTS:
                    collected.append(str(pp))
            if collected:
                collected.sort(key=natural_sort_key)
                self.load_files(collected, input_root=None)

    # ---------------- Loading Folders & Files ----------------

    def action_open_folder(self) -> None:
        start = self.settings.last_input_dir or str(Path.cwd())
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку со сканами дел", start)
        if folder:
            self.load_folder(folder)

    def action_open_files(self) -> None:
        start = self.settings.last_input_dir or str(Path.cwd())
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Выберите файлы изображений",
            start,
            "Изображения (*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp)",
        )
        if files:
            files.sort(key=natural_sort_key)
            self.load_files(files, input_root=str(Path(files[0]).parent))

    def action_select_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку для сохранения результатов", self.output_dir)
        if folder:
            self.output_dir = folder
            self.settings.last_output_dir = folder
            self.btn_out_dir.setToolTip(folder)
            self.btn_reveal_out.setToolTip(folder)
            self.lbl_paths_hint.setText(f"Вывод: {folder}")
            self._update_all_output_paths()

    def action_open_output_dir(self) -> None:
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(self.output_dir)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", self.output_dir])
            else:
                subprocess.Popen(["xdg-open", self.output_dir])
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка", f"Не удалось открыть папку:\n{exc}")

    def load_folder(self, folder: str, auto_resume_prompt: bool = True) -> None:
        files = discover_image_files(folder)
        if not files:
            QMessageBox.warning(self, "Пустая папка", "В выбранной папке и подпапках не найдены изображения.")
            return
        self.settings.last_input_dir = folder
        # Default sibling output folder when none explicitly chosen or previous belongs elsewhere
        default_out = str(Path(folder).parent / f"{Path(folder).name}_готово")
        self.output_dir = default_out
        self.settings.last_output_dir = default_out
        self.btn_out_dir.setToolTip(self.output_dir)
        self.btn_reveal_out.setToolTip(self.output_dir)
        self.lbl_paths_hint.setText(f"Вывод: {self.output_dir}")

        self.load_files(files, input_root=folder, auto_resume_prompt=auto_resume_prompt)

    def load_files(self, files: list[str], input_root: str | None = None, auto_resume_prompt: bool = True) -> None:
        self.input_root = input_root
        self.records.clear()
        self._record_idx_by_normpath.clear()

        store = BatchCheckpointStore(self.output_dir)
        saved_map: dict[str, DocumentRecord] = {}
        if store.exists():
            loaded = store.load()
            done_hits = sum(
                1 for fp in files
                if os.path.normcase(os.path.normpath(fp)) in loaded
                and loaded[os.path.normcase(os.path.normpath(fp))].status != DocStatus.PENDING
            )
            if done_hits > 0:
                if auto_resume_prompt:
                    ans = QMessageBox.question(
                        self,
                        "Найден сохранённый прогресс",
                        f"В папке вывода найдено уже обработанных записей: {done_hits} из {len(files)}.\n\n"
                        "Загрузить статусы и продолжить с места остановки?",
                    )
                    if ans == QMessageBox.StandardButton.Yes:
                        saved_map = loaded
                else:
                    saved_map = loaded

        for idx, fp in enumerate(files):
            norm_k = os.path.normcase(os.path.normpath(fp))
            rel, out_path = ensure_output_path(
                fp,
                self.input_root,
                self.output_dir,
                self.settings.output_format,
                preserve_structure=self.settings.preserve_folder_structure,
            )
            if norm_k in saved_map:
                rec = saved_map[norm_k]
                rec.input_path = fp
                rec.rel_path = rel
                rec.output_path = out_path
            else:
                rec = DocumentRecord(input_path=fp, rel_path=rel, output_path=out_path)
            self.records.append(rec)
            self._record_idx_by_normpath[norm_k] = idx

        self._active_filter = "all"
        self.btn_flt_all.setChecked(True)
        self.btn_flt_review.setChecked(False)
        self.btn_flt_ok.setChecked(False)
        self.btn_flt_err.setChecked(False)

        self._refresh_filter_counts()
        self._rebuild_doc_list()
        self.lbl_status.setText(f"Загружено документов: {len(self.records)}")
        if self.list_docs.count() > 0:
            self.list_docs.setCurrentRow(0)

    def _update_all_output_paths(self) -> None:
        for rec in self.records:
            rel, out_path = ensure_output_path(
                rec.input_path,
                self.input_root,
                self.output_dir,
                self.settings.output_format,
                preserve_structure=self.settings.preserve_folder_structure,
            )
            rec.rel_path = rel
            rec.output_path = out_path

    # ---------------- Queue List & Filtering ----------------

    def _matches_filter(self, rec: DocumentRecord, needle: str) -> bool:
        if needle and needle not in rec.rel_path.lower():
            return False
        if self._active_filter == "review":
            return rec.status == DocStatus.NEEDS_REVIEW
        if self._active_filter == "ok":
            return rec.status in (DocStatus.OK, DocStatus.APPROVED)
        if self._active_filter == "error":
            return rec.status == DocStatus.ERROR
        return True

    def _set_filter(self, key: str) -> None:
        self._active_filter = key
        self.btn_flt_all.setChecked(key == "all")
        self.btn_flt_review.setChecked(key == "review")
        self.btn_flt_ok.setChecked(key == "ok")
        self.btn_flt_err.setChecked(key == "error")
        self._rebuild_doc_list()

    def _format_item_text(self, rec: DocumentRecord) -> tuple[str, QColor, str]:
        sym, color = _status_badge(rec.status)
        extras: list[str] = []
        eff_rot = rec.effective_rotation_90()
        if eff_rot:
            extras.append(f"↻{eff_rot}°")
        eff_ang = rec.effective_deskew_angle()
        if abs(eff_ang) >= 0.15:
            extras.append(f"{eff_ang:+.1f}°")
        if rec.overrides.has_any():
            extras.append("ручн.")
        if rec.dirty:
            extras.append("изм.")
        suffix = f"  [{' '.join(extras)}]" if extras else ""
        tooltip = f"{rec.rel_path}\nСтатус: {rec.status.label}"
        if rec.review_reasons:
            tooltip += "\n" + "\n".join(f"• {r}" for r in rec.review_reasons)
        if rec.error_message:
            tooltip += f"\nОшибка: {rec.error_message}"
        return f"{sym}  {rec.rel_path}{suffix}", QColor(color), tooltip

    def _rebuild_doc_list(self) -> None:
        needle = self.txt_search.text().strip().lower()
        keep_idx = self._current_record_idx
        self.list_docs.blockSignals(True)
        self.list_docs.clear()
        row_to_select = -1
        for idx, rec in enumerate(self.records):
            if not self._matches_filter(rec, needle):
                continue
            txt, color, tip = self._format_item_text(rec)
            item = QListWidgetItem(txt)
            item.setData(Qt.ItemDataRole.UserRole, idx)
            item.setForeground(color)
            item.setToolTip(tip)
            self.list_docs.addItem(item)
            if idx == keep_idx:
                row_to_select = self.list_docs.count() - 1
        self.list_docs.blockSignals(False)

        if row_to_select >= 0:
            self.list_docs.setCurrentRow(row_to_select)
        elif self.list_docs.count() > 0:
            self.list_docs.setCurrentRow(0)

    def _update_single_list_item(self, rec_idx: int) -> None:
        rec = self.records[rec_idx]
        txt, color, tip = self._format_item_text(rec)
        for row in range(self.list_docs.count()):
            item = self.list_docs.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == rec_idx:
                item.setText(txt)
                item.setForeground(color)
                item.setToolTip(tip)
                break

    def _unsaved_records_count(self) -> int:
        return sum(
            1
            for r in self.records
            if r.dirty
            or r.status in (DocStatus.PENDING, DocStatus.NEEDS_REVIEW, DocStatus.ERROR)
            or (
                r.status in (DocStatus.OK, DocStatus.APPROVED)
                and (not r.output_path or not Path(r.output_path).is_file())
            )
        )

    def _update_save_all_badge(self) -> None:
        unsaved = self._unsaved_records_count()
        if unsaved > 0:
            self.btn_save_all.setText(f"💾 Сохранить всё ({unsaved})")
            self.btn_save_all.setObjectName("primaryBtn")
        else:
            self.btn_save_all.setText("💾 Сохранить всё")
            self.btn_save_all.setObjectName("")
        self.btn_save_all.style().unpolish(self.btn_save_all)
        self.btn_save_all.style().polish(self.btn_save_all)

    def _refresh_filter_counts(self) -> None:
        total = len(self.records)
        rev = sum(1 for r in self.records if r.status == DocStatus.NEEDS_REVIEW)
        ok = sum(1 for r in self.records if r.status in (DocStatus.OK, DocStatus.APPROVED))
        err = sum(1 for r in self.records if r.status == DocStatus.ERROR)
        self.btn_flt_all.setText(f"Все ({total})")
        self.btn_flt_review.setText(f"Пров. ({rev})")
        self.btn_flt_ok.setText(f"Ок ({ok})")
        self.btn_flt_err.setText(f"Ош. ({err})")
        self.lbl_counters.setText(f"Готово: {ok} • Проверка: {rev} • Ошибки: {err}")
        self._update_save_all_badge()

    def _current_record(self) -> DocumentRecord | None:
        if 0 <= self._current_record_idx < len(self.records):
            return self.records[self._current_record_idx]
        return None

    def _on_list_selection_changed(self, current: QListWidgetItem | None, _prev) -> None:
        if current is None:
            return
        rec_idx = int(current.data(Qt.ItemDataRole.UserRole))
        if rec_idx == self._current_record_idx:
            return
        self._current_record_idx = rec_idx
        self._load_current_record(reset_view=True)

    # ---------------- Preview & Manual Editing ----------------

    def _load_current_record(self, reset_view: bool = False) -> None:
        rec = self._current_record()
        if rec is None:
            return
        if self._cached_source_path != rec.input_path:
            self._cached_source_bgr = read_image(rec.input_path)
            self._cached_source_path = rec.input_path
        self._sync_manual_controls(rec)
        self._update_review_banner(rec)
        self._schedule_preview(delay_ms=0, force_fast=True, reset_view=reset_view)

    def _sync_manual_controls(self, rec: DocumentRecord) -> None:
        self._updating_controls = True
        try:
            ang = rec.effective_deskew_angle()
            self.spin_angle.setValue(ang)
            self.slider_angle.setValue(int(round(ang * 10)))
            eff_contrast = rec.overrides.contrast if rec.overrides.contrast is not None else self.settings.contrast
            self.spin_contrast.setValue(int(eff_contrast))
            self.slider_contrast.setValue(int(eff_contrast))
            conf_pct = f"{rec.orientation_confidence * 100:.0f}%" if rec.orientation_confidence > 0 else "—"
            self.lbl_page_info.setText(
                f"{rec.rel_path}\n"
                f"ИИ поворот: {rec.detected_rotation_90}° (увер. {conf_pct})  •  Наклон: {rec.detected_skew_angle:+.1f}°\n"
                f"DPI: {rec.source_dpi}  •  Движок: {rec.engine_used or '—'}"
            )
        finally:
            self._updating_controls = False

    def _update_review_banner(self, rec: DocumentRecord) -> None:
        if rec.status == DocStatus.NEEDS_REVIEW and rec.review_reasons:
            self.lbl_review_banner.setText("Требуется проверка: " + "  •  ".join(rec.review_reasons))
            self.review_banner.setVisible(True)
        elif rec.status == DocStatus.ERROR and rec.error_message:
            self.lbl_review_banner.setText(f"Ошибка: {rec.error_message}")
            self.review_banner.setVisible(True)
        else:
            self.review_banner.setVisible(False)

    def _schedule_preview(self, delay_ms: int = 90, force_fast: bool = True, reset_view: bool = False) -> None:
        self._pending_force_fast = force_fast
        self._pending_reset_view = reset_view
        if delay_ms <= 0:
            self._preview_debounce.stop()
            self._run_preview_now()
        else:
            self._preview_debounce.start(delay_ms)

    def _run_preview_now(self) -> None:
        rec = self._current_record()
        if rec is None:
            return
        self._preview_seq += 1
        seq_id = self._preview_seq
        force_fast = getattr(self, "_pending_force_fast", True)
        reset_view = getattr(self, "_pending_reset_view", False)

        # Keep strong reference until thread fully finishes to avoid premature QThread destruction
        thread = QThread()
        task = PreviewTask(
            seq_id=seq_id,
            pipeline=self.pipeline,
            record=rec,
            settings=self.settings,
            save_output=False,
            force_fast=force_fast,
            cached_source_bgr=self._cached_source_bgr if self._cached_source_path == rec.input_path else None,
        )
        task.moveToThread(thread)
        thread.started.connect(task.run)
        task.finished.connect(lambda sid, res, rv=reset_view: self._on_preview_done(sid, res, rv))
        task.failed.connect(self._on_preview_failed)
        task.finished.connect(thread.quit)
        task.failed.connect(thread.quit)

        def _cleanup_thread(t: QThread = thread, w: PreviewTask = task) -> None:
            self._active_preview_threads.discard(t)
            w.deleteLater()
            t.deleteLater()

        thread.finished.connect(_cleanup_thread)
        self._active_preview_threads.add(thread)
        self._preview_thread = thread
        self._preview_worker = task
        thread.start()

    def _on_preview_done(self, seq_id: int, res: PreviewResult, reset_view: bool) -> None:
        if seq_id != self._preview_seq:
            return
        self._cached_aligned_bgr = res.source_bgr
        oh, ow = res.output_bgr.shape[:2]
        meta = f"{ow}×{oh} • {res.record.processing_ms:.0f} мс"
        self.preview_widget.set_images(
            source_bgr=res.source_bgr,
            output_bgr=res.output_bgr,
            quad_norm=res.quad_norm,
            meta_text=meta,
            reset_view=reset_view,
        )
        self._sync_manual_controls(res.record)
        self._update_review_banner(res.record)
        self._update_single_list_item(self._current_record_idx)

    def _on_preview_failed(self, seq_id: int, err: str) -> None:
        if seq_id != self._preview_seq:
            return
        self.lbl_status.setText(f"Ошибка предпросмотра: {err}")

    def _mark_record_dirty(self, rec: DocumentRecord) -> None:
        rec.dirty = True
        if 0 <= self._current_record_idx < len(self.records) and self.records[self._current_record_idx] is rec:
            self._update_single_list_item(self._current_record_idx)
        self._update_save_all_badge()

    def _on_angle_slider_changed(self, value: int) -> None:
        if self._updating_controls:
            return
        deg = value / 10.0
        self._updating_controls = True
        self.spin_angle.setValue(deg)
        self._updating_controls = False
        rec = self._current_record()
        if rec is not None:
            rec.overrides.deskew_angle = deg
            self._mark_record_dirty(rec)
            self._schedule_preview(delay_ms=70, force_fast=True)

    def _on_angle_spin_changed(self, deg: float) -> None:
        if self._updating_controls:
            return
        self._updating_controls = True
        self.slider_angle.setValue(int(round(deg * 10)))
        self._updating_controls = False
        rec = self._current_record()
        if rec is not None:
            rec.overrides.deskew_angle = float(deg)
            self._mark_record_dirty(rec)
            self._schedule_preview(delay_ms=70, force_fast=True)

    def _on_contrast_slider_changed(self, value: int) -> None:
        if self._updating_controls:
            return
        self._updating_controls = True
        self.spin_contrast.setValue(int(value))
        self._updating_controls = False
        rec = self._current_record()
        if rec is not None:
            rec.overrides.contrast = int(value)
            self._mark_record_dirty(rec)
            self._schedule_preview(delay_ms=60, force_fast=True)

    def _on_contrast_spin_changed(self, value: int) -> None:
        if self._updating_controls:
            return
        self._updating_controls = True
        self.slider_contrast.setValue(int(value))
        self._updating_controls = False
        rec = self._current_record()
        if rec is not None:
            rec.overrides.contrast = int(value)
            self._mark_record_dirty(rec)
            self._schedule_preview(delay_ms=60, force_fast=True)

    def action_reset_contrast_auto(self) -> None:
        rec = self._current_record()
        if rec is None:
            return
        rec.overrides.contrast = None
        self._updating_controls = True
        self.spin_contrast.setValue(int(self.settings.contrast))
        self.slider_contrast.setValue(int(self.settings.contrast))
        self._updating_controls = False
        self._mark_record_dirty(rec)
        self._schedule_preview(delay_ms=0, force_fast=True)

    def action_rotate_step(self, delta_cw: int) -> None:
        rec = self._current_record()
        if rec is None:
            return
        base = rec.effective_rotation_90()
        rec.overrides.rotation_90 = (base + delta_cw) % 360
        self._mark_record_dirty(rec)
        # 4-corner quad lives in original source coords before rotation, so it stays intact!
        self._schedule_preview(delay_ms=0, force_fast=True, reset_view=False)

    def action_reset_angle_auto(self) -> None:
        rec = self._current_record()
        if rec is None:
            return
        rec.overrides.deskew_angle = None
        self._mark_record_dirty(rec)
        self._schedule_preview(delay_ms=0, force_fast=True)

    def action_auto_crop(self) -> None:
        rec = self._current_record()
        if rec is None:
            return
        rec.overrides.disable_crop = False
        rec.overrides.quad_norm = None
        rec.overrides.crop_box_norm = None
        self._mark_record_dirty(rec)
        self._schedule_preview(delay_ms=0, force_fast=True)

    def action_full_page(self) -> None:
        rec = self._current_record()
        if rec is None:
            return
        rec.overrides.disable_crop = True
        rec.overrides.quad_norm = full_page_quad_norm()
        rec.overrides.crop_box_norm = (0.0, 0.0, 1.0, 1.0)
        self._mark_record_dirty(rec)
        self._schedule_preview(delay_ms=0, force_fast=True)

    def action_reset_overrides(self) -> None:
        rec = self._current_record()
        if rec is None:
            return
        rec.overrides.clear()
        self._mark_record_dirty(rec)
        self._schedule_preview(delay_ms=0, force_fast=True, reset_view=True)

    def _on_canvas_quad_changed(self, quad_norm: list[list[float]]) -> None:
        if self._cached_source_bgr is None or not quad_norm or len(quad_norm) != 4:
            return
        sh, sw = self._cached_source_bgr.shape[:2]
        quad_px = quad_norm_to_px(quad_norm, sw, sh)
        warped = warp_perspective_quad(self._cached_source_bgr, quad_px)
        rec = self._current_record()
        if rec is not None:
            warped = rotate_90_cw(warped, rec.effective_rotation_90())
        eff_color = (rec.overrides.color_mode if rec else None) or self.settings.color_mode
        eff_contrast = (
            int(rec.overrides.contrast)
            if rec is not None and rec.overrides.contrast is not None
            else int(self.settings.contrast)
        )
        if eff_color == ColorMode.BW and abs(eff_contrast) >= 1:
            warped = self.pipeline.opencv.apply_contrast(warped, eff_contrast)
            out_live = self.pipeline.opencv.apply_color_mode(warped, eff_color)
        else:
            out_live = warped if eff_color == ColorMode.NATURAL else self.pipeline.opencv.apply_color_mode(warped, eff_color)
            if abs(eff_contrast) >= 1:
                out_live = self.pipeline.opencv.apply_contrast(out_live, eff_contrast)
        self.preview_widget.canvas_result.set_image(out_live, reset_view=False)

    def _on_canvas_quad_committed(self, quad_norm: list[list[float]]) -> None:
        rec = self._current_record()
        if rec is None or not quad_norm or len(quad_norm) != 4:
            return
        rec.overrides.disable_crop = False
        rec.overrides.quad_norm = [[float(p[0]), float(p[1])] for p in quad_norm]
        self._mark_record_dirty(rec)
        self._schedule_preview(delay_ms=40, force_fast=True)

    # ---------------- Navigation & Save ----------------

    def action_prev_doc(self) -> None:
        row = self.list_docs.currentRow()
        if row > 0:
            self.list_docs.setCurrentRow(row - 1)

    def action_next_doc(self) -> None:
        row = self.list_docs.currentRow()
        if 0 <= row < self.list_docs.count() - 1:
            self.list_docs.setCurrentRow(row + 1)

    def action_skip_doc(self) -> None:
        rec = self._current_record()
        if rec is None:
            return
        if rec.status == DocStatus.PENDING:
            rec.status = DocStatus.SKIPPED
            self._update_single_list_item(self._current_record_idx)
            BatchCheckpointStore(self.output_dir).append(rec)
            self._refresh_filter_counts()
        self.action_next_doc()

    def action_save_and_next(self) -> None:
        rec = self._current_record()
        if rec is None or self._is_batch_running:
            return
        if not rec.output_path:
            rel, out_path = ensure_output_path(
                rec.input_path,
                self.input_root,
                self.output_dir,
                self.settings.output_format,
                preserve_structure=self.settings.preserve_folder_structure,
            )
            rec.rel_path = rel
            rec.output_path = out_path

        try:
            rec.status = DocStatus.APPROVED
            res = self.pipeline.process_file(
                rec,
                self.settings,
                save_output=True,
                force_preview_fast=False,
                cached_source_bgr=self._cached_source_bgr if self._cached_source_path == rec.input_path else None,
            )
            rec.status = DocStatus.APPROVED
            rec.dirty = False
            BatchCheckpointStore(self.output_dir).append(rec)
            self._on_preview_done(self._preview_seq, res, reset_view=False)
            self._refresh_filter_counts()
            self.lbl_status.setText(f"Сохранено: {Path(rec.output_path).name}")
            self.action_next_doc()
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка сохранения", str(exc))

    def action_reset_all(self, skip_confirm: bool = False) -> None:
        if not self.records or self._is_batch_running:
            return
        if not skip_confirm:
            ans = QMessageBox.question(
                self,
                "Сбросить всё",
                f"Сбросить все ручные правки, статусы и файл прогресса (.archivescan_state.jsonl) "
                f"для всех {len(self.records)} документов?\n\n"
                "Уже сохранённые изображения на диске останутся нетронутыми до повторного сохранения.",
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        for rec in self.records:
            rec.overrides.clear()
            rec.status = DocStatus.PENDING
            rec.dirty = False
            rec.review_reasons.clear()
            rec.error_message = ""
            rec.detected_rotation_90 = 0
            rec.orientation_confidence = 0.0
            rec.detected_skew_angle = 0.0
            rec.skew_confidence = 0.0
            rec.quad_norm = None
            rec.quad_confidence = 0.0
        BatchCheckpointStore(self.output_dir).clear()
        self.progress_bar.setValue(0)
        self._refresh_filter_counts()
        self._rebuild_doc_list()
        if self._current_record() is not None:
            self._sync_manual_controls(self._current_record())
            self._update_review_banner(self._current_record())
            self._schedule_preview(delay_ms=0, force_fast=True, reset_view=True)
        self.lbl_status.setText("Все правки и статусы сброшены. Файл прогресса удалён.")

    def action_save_all(self, skip_confirm: bool = False) -> None:
        if not self.records:
            if not skip_confirm:
                QMessageBox.warning(self, "Нет файлов", "Сначала откройте папку или выберите файлы со сканами.")
            return
        if self._is_batch_running:
            return
        unsaved = self._unsaved_records_count()
        if unsaved == 0:
            if not skip_confirm:
                QMessageBox.information(self, "Всё сохранено", "Все документы уже обработаны и сохранены.")
            return
        if not skip_confirm:
            dirty_cnt = sum(1 for r in self.records if r.dirty)
            msg = (
                f"К сохранению: {unsaved} из {len(self.records)} документов"
                + (f" (изменённых вручную: {dirty_cnt})" if dirty_cnt else "")
                + f".\nРучные правки будут учтены.\n\nПапка вывода:\n{self.output_dir}\n\nСохранить всё сейчас?"
            )
            ans = QMessageBox.question(self, "Сохранить всё", msg)
            if ans != QMessageBox.StandardButton.Yes:
                return
        self._launch_batch_worker(resume=True)

    def action_finish_case(self, interactive: bool = True) -> None:
        if self._is_batch_running:
            return
        if not self.records:
            BatchCheckpointStore(self.output_dir).clear()
            if interactive and Path(self.output_dir).is_dir():
                self.action_open_output_dir()
            return

        unsaved = self._unsaved_records_count()
        if unsaved > 0 and interactive:
            box = QMessageBox(self)
            box.setWindowTitle("Завершить дело")
            box.setIcon(QMessageBox.Icon.Question)
            box.setText(
                f"Осталось несохранённых или изменённых документов: {unsaved}.\n"
                "Сохранить их перед завершением дела?"
            )
            btn_save = box.addButton("Сохранить и завершить", QMessageBox.ButtonRole.AcceptRole)
            btn_as_is = box.addButton("Завершить как есть", QMessageBox.ButtonRole.DestructiveRole)
            btn_cancel = box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(btn_save)
            box.exec()
            clicked = box.clickedButton()
            if clicked == btn_cancel:
                return
            if clicked == btn_save:
                self._finish_after_batch = True
                self.action_save_all(skip_confirm=True)
                return
            if clicked != btn_as_is:
                return

        self._complete_finish_case(interactive=interactive)

    def _complete_finish_case(self, interactive: bool = True) -> None:
        BatchCheckpointStore(self.output_dir).clear()
        saved_count = sum(1 for r in self.records if r.output_path and Path(r.output_path).is_file())
        self.lbl_status.setText("Дело завершено — временный файл прогресса (.archivescan_state.jsonl) удалён.")
        if not interactive:
            return
        box = QMessageBox(self)
        box.setWindowTitle("Дело завершено")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText(
            f"Готово! Сохранено документов: {saved_count} из {len(self.records)}.\n"
            "Временный файл прогресса (.archivescan_state.jsonl) удалён.\n\n"
            f"Папка вывода:\n{self.output_dir}"
        )
        btn_open = box.addButton("Открыть папку с готовыми документами", QMessageBox.ButtonRole.AcceptRole)
        btn_pdf = box.addButton("Собрать PDF и открыть папку", QMessageBox.ButtonRole.ActionRole)
        btn_close = box.addButton("Закрыть окно", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_open)
        box.exec()
        clicked = box.clickedButton()
        if clicked == btn_open:
            self.action_open_output_dir()
        elif clicked == btn_pdf:
            ready_paths = [
                r.output_path for r in self.records if r.output_path and Path(r.output_path).is_file()
            ]
            if not ready_paths:
                QMessageBox.warning(self, "Нет готовых файлов", "Нет сохранённых изображений для сборки PDF.")
                return
            pdf_path = str(Path(self.output_dir) / "дело_готово.pdf")
            self._open_folder_after_pdf = True
            self._start_pdf_worker(mode="single", image_paths=ready_paths, pdf_path=pdf_path)
        elif clicked == btn_close:
            self.close()

    # ---------------- Batch Processing ----------------

    def action_start_batch(self) -> None:
        if not self.records:
            QMessageBox.warning(self, "Нет файлов", "Сначала откройте папку или выберите файлы со сканами.")
            return
        if self._is_batch_running:
            return

        done_already = sum(
            1 for r in self.records
            if not r.dirty and r.status in (DocStatus.OK, DocStatus.APPROVED) and Path(r.output_path).is_file()
        )
        remaining = len(self.records) - done_already
        if remaining == 0:
            ans = QMessageBox.question(
                self,
                "Всё уже обработано",
                f"Все {len(self.records)} файлов уже сохранены в папке вывода.\nПерезапустить обработку заново?",
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
            resume = False
            for r in self.records:
                r.status = DocStatus.PENDING
                r.review_reasons.clear()
        else:
            resume = True
            msg = (
                f"Всего файлов: {len(self.records)}\n"
                f"К обработке: {remaining} (пропущено готовых: {done_already})\n"
                f"Папка вывода:\n{self.output_dir}\n\n"
                "Запустить пакетную обработку?"
            )
            ans = QMessageBox.question(self, "Подтверждение пакета", msg)
            if ans != QMessageBox.StandardButton.Yes:
                return

        self._launch_batch_worker(resume=resume)

    def _launch_batch_worker(self, resume: bool = True) -> None:
        done_already = (
            sum(
                1 for r in self.records
                if not r.dirty and r.status in (DocStatus.OK, DocStatus.APPROVED) and r.output_path and Path(r.output_path).is_file()
            )
            if resume
            else 0
        )
        self._set_batch_ui_state(running=True)
        self.progress_bar.setMaximum(max(1, len(self.records)))
        self.progress_bar.setValue(done_already)

        self._batch_processor = BatchProcessor(self.pipeline)
        self._batch_thread = QThread(self)
        self._batch_worker = BatchWorker(
            processor=self._batch_processor,
            records=self.records,
            settings=self.settings,
            output_dir=self.output_dir,
            input_root=self.input_root,
            resume_from_checkpoint=resume,
        )
        self._batch_worker.moveToThread(self._batch_thread)
        self._batch_thread.started.connect(self._batch_worker.run)
        self._batch_worker.progress.connect(self._on_batch_progress)
        self._batch_worker.finished.connect(self._on_batch_finished)
        self._batch_worker.failed.connect(self._on_batch_failed)
        self._batch_worker.finished.connect(self._batch_thread.quit)
        self._batch_worker.failed.connect(self._batch_thread.quit)
        self._batch_thread.finished.connect(self._batch_worker.deleteLater)
        self._batch_thread.finished.connect(self._batch_thread.deleteLater)
        self._batch_thread.start()

    def action_toggle_pause(self) -> None:
        if not self._batch_processor:
            return
        if self._batch_processor.is_paused:
            self._batch_processor.resume()
            self.btn_batch_pause.setText("Пауза")
            self.lbl_status.setText("Обработка возобновлена…")
        else:
            self._batch_processor.pause()
            self.btn_batch_pause.setText("Продолжить")
            self.lbl_status.setText("Пауза. Нажмите «Продолжить» для возобновления.")

    def action_stop_batch(self) -> None:
        if self._batch_processor:
            self._batch_processor.cancel()
            self.lbl_status.setText("Останавливаем обработку (ждём завершения текущих страниц)…")

    def _set_batch_ui_state(self, running: bool) -> None:
        self._is_batch_running = running
        self.btn_batch_start.setVisible(not running)
        self.btn_batch_pause.setVisible(running)
        self.btn_batch_pause.setText("Пауза")
        self.btn_batch_stop.setVisible(running)
        self.btn_open_folder.setEnabled(not running)
        self.btn_open_files.setEnabled(not running)
        self.btn_save_next.setEnabled(not running)
        self.btn_save_all.setEnabled(not running)
        self.btn_reset_all.setEnabled(not running)
        self.btn_finish_case.setEnabled(not running)
        self.btn_pdf.setEnabled(not running)

    def _on_batch_progress(self, prog: BatchProgress) -> None:
        self.progress_bar.setMaximum(max(1, prog.total))
        self.progress_bar.setValue(prog.done)
        if prog.latest_record is not None:
            k = os.path.normcase(os.path.normpath(prog.latest_record.input_path))
            idx = self._record_idx_by_normpath.get(k)
            if idx is not None:
                self._update_single_list_item(idx)
        if not self._counts_dirty_timer.isActive():
            self._counts_dirty_timer.start()

        if prog.phase == "pdf":
            self.lbl_status.setText(prog.message or "Сборка PDF по папкам…")
        else:
            eta_str = _format_eta(prog.eta_sec) if prog.eta_sec > 0 else "…"
            self.lbl_status.setText(
                f"Обработка: {prog.done}/{prog.total}  •  {prog.pages_per_sec:.1f} стр/с  •  Осталось: {eta_str}"
            )

    def _on_batch_finished(self, prog: BatchProgress) -> None:
        self._set_batch_ui_state(running=False)
        self._batch_processor = None
        self._refresh_filter_counts()
        self._rebuild_doc_list()
        if prog.phase == "cancelled":
            self._finish_after_batch = False
            self.lbl_status.setText(f"Остановлено: {prog.done}/{prog.total}. Прогресс сохранён.")
            QMessageBox.information(self, "Остановлено", f"Обработано {prog.done} из {prog.total}.\nПри следующем запуске можно продолжить с места остановки.")
        elif self._finish_after_batch:
            self._finish_after_batch = False
            self._complete_finish_case(interactive=True)
        else:
            self.lbl_status.setText(f"Готово: {prog.ok} успешно, {prog.review} на проверку, {prog.errors} ошибок.")
            review_hint = (
                f"\n\nОтмечено «На проверку»: {prog.review}. Нажмите F, чтобы просмотреть только их."
                if prog.review > 0
                else ""
            )
            QMessageBox.information(
                self,
                "Пакет завершён",
                f"Успешно: {prog.ok}\nНа проверку: {prog.review}\nОшибок: {prog.errors}{review_hint}\n\n"
                f"Папка вывода:\n{self.output_dir}",
            )

    def _on_batch_failed(self, err: str) -> None:
        self._finish_after_batch = False
        self._set_batch_ui_state(running=False)
        self._batch_processor = None
        QMessageBox.critical(self, "Ошибка пакетной обработки", err)

    # ---------------- PDF Export ----------------

    def action_export_single_pdf(self) -> None:
        ready_paths = [
            r.output_path for r in self.records
            if r.output_path and Path(r.output_path).is_file()
        ]
        if not ready_paths:
            QMessageBox.warning(self, "Нет готовых файлов", "Сначала обработайте хотя бы один документ.")
            return
        default_pdf = str(Path(self.output_dir) / "дело_готово.pdf")
        pdf_path, _ = QFileDialog.getSaveFileName(self, "Сохранить PDF", default_pdf, "PDF (*.pdf)")
        if not pdf_path:
            return
        if not pdf_path.lower().endswith(".pdf"):
            pdf_path += ".pdf"
        self._start_pdf_worker(mode="single", image_paths=ready_paths, pdf_path=pdf_path)

    def action_export_folder_pdfs(self) -> None:
        if not Path(self.output_dir).is_dir():
            QMessageBox.warning(self, "Нет папки вывода", "Папка вывода ещё не создана.")
            return
        self._start_pdf_worker(mode="per_folder", output_root=self.output_dir)

    def _start_pdf_worker(
        self,
        mode: str,
        image_paths: list[str] | None = None,
        pdf_path: str = "",
        output_root: str = "",
    ) -> None:
        self.btn_pdf.setEnabled(False)
        self.lbl_status.setText("Сборка PDF…")
        self._pdf_thread = QThread(self)
        self._pdf_worker = PdfWorker(
            mode=mode,
            image_paths=image_paths,
            pdf_path=pdf_path,
            output_root=output_root,
            jpeg_quality=self.settings.jpeg_quality,
        )
        self._pdf_worker.moveToThread(self._pdf_thread)
        self._pdf_thread.started.connect(self._pdf_worker.run)
        self._pdf_worker.progress.connect(lambda i, t, p: self.lbl_status.setText(f"Сборка PDF: {i}/{t} ({Path(p).name})"))
        self._pdf_worker.finished.connect(self._on_pdf_done)
        self._pdf_worker.failed.connect(self._on_pdf_failed)
        self._pdf_worker.finished.connect(self._pdf_thread.quit)
        self._pdf_worker.failed.connect(self._pdf_thread.quit)
        self._pdf_thread.finished.connect(self._pdf_worker.deleteLater)
        self._pdf_thread.finished.connect(self._pdf_thread.deleteLater)
        self._pdf_thread.start()

    def _on_pdf_done(self, msg: str) -> None:
        self.btn_pdf.setEnabled(True)
        self.lbl_status.setText("Сборка PDF завершена")
        should_open = self._open_folder_after_pdf
        self._open_folder_after_pdf = False
        if should_open:
            self.action_open_output_dir()
        QMessageBox.information(self, "PDF готов", msg)

    def _on_pdf_failed(self, err: str) -> None:
        self._open_folder_after_pdf = False
        self.btn_pdf.setEnabled(True)
        self.lbl_status.setText("Ошибка сборки PDF")
        QMessageBox.critical(self, "Ошибка PDF", err)

    # ---------------- Shutdown ----------------

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._is_batch_running and self._batch_processor:
            ans = QMessageBox.question(
                self,
                "Идёт обработка",
                "Пакетная обработка ещё выполняется. Остановить её и сохранить прогресс перед выходом?",
            )
            if ans != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

        dirty_docs = sum(1 for r in self.records if r.dirty)
        if dirty_docs > 0:
            ans = QMessageBox.question(
                self,
                "Несохранённые правки",
                f"Есть несохранённые ручные правки ({dirty_docs} док.).\n"
                "Закрыть программу без сохранения этих правок?",
            )
            if ans != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

        if self._settings_dirty:
            box = QMessageBox(self)
            box.setWindowTitle("Несохранённые настройки")
            box.setIcon(QMessageBox.Icon.Question)
            box.setText("Вы изменили настройки программы.\nСохранить их как настройки по умолчанию перед выходом?")
            btn_save = box.addButton("Сохранить", QMessageBox.ButtonRole.AcceptRole)
            btn_discard = box.addButton("Не сохранять", QMessageBox.ButtonRole.DestructiveRole)
            btn_cancel = box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(btn_save)
            box.exec()
            clicked = box.clickedButton()
            if clicked == btn_cancel:
                event.ignore()
                return
            if clicked == btn_save:
                save_settings(self.settings)
                self._saved_settings_snapshot = self._settings_snapshot(self.settings)
                self._settings_dirty = False
            elif clicked != btn_discard:
                event.ignore()
                return

        if self._is_batch_running and self._batch_processor:
            self._batch_processor.cancel()
            if self._batch_thread is not None and self._batch_thread.isRunning():
                self._batch_thread.wait(5000)

        for t in list(self._active_preview_threads):
            if t.isRunning():
                t.quit()
                t.wait(2500)
        self._active_preview_threads.clear()

        if self._pdf_thread is not None and self._pdf_thread.isRunning():
            self._pdf_thread.quit()
            self._pdf_thread.wait(2500)

        # Auto-delete checkpoint JSONL when every document in the session is cleanly saved
        if self.records:
            saved_cnt = sum(1 for r in self.records if r.output_path and Path(r.output_path).is_file())
            if saved_cnt >= 1 and self._unsaved_records_count() == 0:
                BatchCheckpointStore(self.output_dir).clear()

        super().closeEvent(event)


def launch_app() -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    win = MainWindow()
    win.show()
    return app.exec()
