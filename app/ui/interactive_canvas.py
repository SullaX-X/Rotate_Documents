from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QMouseEvent, QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)


def bgr_to_qimage(img_bgr: np.ndarray) -> QImage:
    """Convert BGR numpy array to detached QImage."""
    if img_bgr.ndim == 2:
        h, w = img_bgr.shape
        qimg = QImage(img_bgr.data, w, h, w, QImage.Format.Format_Grayscale8)
        return qimg.copy()
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
    return qimg.copy()


class DocumentCanvas(QWidget):
    """Zoomable, pannable document canvas with optional alignment grid and 8-handle crop box."""

    cropBoxChanged = Signal(float, float, float, float)  # x, y, w, h normalized [0..1]
    cropBoxCommitted = Signal(float, float, float, float)

    HANDLE_PX = 9.0
    MIN_CROP_NORM = 0.04

    def __init__(self, title: str = "", editable_crop: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.title = title
        self.editable_crop = editable_crop
        self._qimage: QImage | None = None
        self._crop_norm: tuple[float, float, float, float] | None = None
        self._show_grid: bool = False
        self._theme: str = "dark"
        self._zoom: float = 1.0
        self._pan_offset = QPointF(0.0, 0.0)
        self._placeholder: str = "Выберите папку или перетащите сканы сюда"

        # Interaction state
        self._drag_mode: str | None = None  # None | "pan" | "move" | "l" | "r" | "t" | "b" | "tl" | "tr" | "bl" | "br"
        self._drag_start_pos = QPointF()
        self._drag_start_crop: tuple[float, float, float, float] | None = None
        self._drag_start_pan = QPointF()

        self.setMouseTracking(True)
        self.setMinimumSize(220, 220)

    def set_image(self, img_bgr: np.ndarray | None, reset_view: bool = False) -> None:
        self._qimage = bgr_to_qimage(img_bgr) if img_bgr is not None else None
        if reset_view:
            self._zoom = 1.0
            self._pan_offset = QPointF(0.0, 0.0)
        self.update()

    def set_crop_box(self, crop_norm: tuple[float, float, float, float] | None) -> None:
        self._crop_norm = crop_norm
        self.update()

    def set_show_grid(self, enabled: bool) -> None:
        self._show_grid = bool(enabled)
        self.update()

    def set_theme(self, theme: str) -> None:
        self._theme = "light" if theme == "light" else "dark"
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._pan_offset = QPointF(0.0, 0.0)
        self.update()

    def zoom_by(self, factor: float) -> None:
        self._zoom = max(0.3, min(8.0, self._zoom * factor))
        self.update()

    def _image_draw_rect(self) -> QRectF:
        if self._qimage is None or self._qimage.isNull():
            return QRectF()
        pad_top = 24.0 if self.title else 8.0
        pad = 12.0
        avail_w = max(20.0, self.width() - pad * 2)
        avail_h = max(20.0, self.height() - pad_top - pad)
        iw = float(self._qimage.width())
        ih = float(self._qimage.height())
        base_scale = min(avail_w / iw, avail_h / ih)
        scale = base_scale * self._zoom
        dw = iw * scale
        dh = ih * scale
        cx = self.width() / 2.0 + self._pan_offset.x()
        cy = pad_top + avail_h / 2.0 + self._pan_offset.y()
        return QRectF(cx - dw / 2.0, cy - dh / 2.0, dw, dh)

    def _crop_widget_rect(self, img_rect: QRectF) -> QRectF:
        if self._crop_norm is None or img_rect.isEmpty():
            return QRectF()
        nx, ny, nw, nh = self._crop_norm
        return QRectF(
            img_rect.x() + nx * img_rect.width(),
            img_rect.y() + ny * img_rect.height(),
            nw * img_rect.width(),
            nh * img_rect.height(),
        )

    def _hit_test(self, pos: QPointF, crop_rect: QRectF) -> str | None:
        if not self.editable_crop or crop_rect.isEmpty():
            return None
        tol = self.HANDLE_PX + 2.0
        left = abs(pos.x() - crop_rect.left()) <= tol and (crop_rect.top() - tol <= pos.y() <= crop_rect.bottom() + tol)
        right = abs(pos.x() - crop_rect.right()) <= tol and (crop_rect.top() - tol <= pos.y() <= crop_rect.bottom() + tol)
        top = abs(pos.y() - crop_rect.top()) <= tol and (crop_rect.left() - tol <= pos.x() <= crop_rect.right() + tol)
        bottom = abs(pos.y() - crop_rect.bottom()) <= tol and (crop_rect.left() - tol <= pos.x() <= crop_rect.right() + tol)

        if top and left:
            return "tl"
        if top and right:
            return "tr"
        if bottom and left:
            return "bl"
        if bottom and right:
            return "br"
        if left:
            return "l"
        if right:
            return "r"
        if top:
            return "t"
        if bottom:
            return "b"
        if crop_rect.contains(pos):
            return "move"
        return None

    def _cursor_for_mode(self, mode: str | None) -> Qt.CursorShape:
        if mode in ("tl", "br"):
            return Qt.CursorShape.SizeFDiagCursor
        if mode in ("tr", "bl"):
            return Qt.CursorShape.SizeBDiagCursor
        if mode in ("l", "r"):
            return Qt.CursorShape.SizeHorCursor
        if mode in ("t", "b"):
            return Qt.CursorShape.SizeVerCursor
        if mode == "move":
            return Qt.CursorShape.SizeAllCursor
        if mode == "pan":
            return Qt.CursorShape.ClosedHandCursor
        return Qt.CursorShape.ArrowCursor

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        is_light = self._theme == "light"
        bg_color = QColor("#E6EBF2") if is_light else QColor("#111318")
        border_col = QColor("#CBD5E1") if is_light else QColor("#2A2F3A")
        title_col = QColor("#334155") if is_light else QColor("#8E9BB0")
        placeholder_col = QColor("#64748B") if is_light else QColor("#6B7485")
        shadow_col = QColor(15, 23, 42, 42) if is_light else QColor(0, 0, 0, 100)
        dim_col = QColor(15, 23, 42, 78) if is_light else QColor(0, 0, 0, 118)

        # Theme-aware canvas background + subtle frame border
        p.fillRect(self.rect(), bg_color)
        p.setPen(QPen(border_col, 1))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))

        if self.title:
            p.setPen(title_col)
            p.drawText(QRectF(10, 4, self.width() - 20, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.title)

        if self._qimage is None or self._qimage.isNull():
            p.setPen(placeholder_col)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._placeholder)
            return

        img_rect = self._image_draw_rect()
        # Subtle shadow behind document
        p.fillRect(img_rect.translated(3, 3), shadow_col)
        p.drawImage(img_rect, self._qimage)

        # Alignment grid overlay (helps inspect horizontal straightness)
        if self._show_grid:
            grid_pen = QPen(QColor(37, 99, 235, 95) if is_light else QColor(80, 175, 255, 85), 1, Qt.PenStyle.DashLine)
            p.setPen(grid_pen)
            cols, rows = 8, 10
            for i in range(1, cols):
                gx = img_rect.left() + img_rect.width() * (i / cols)
                p.drawLine(QPointF(gx, img_rect.top()), QPointF(gx, img_rect.bottom()))
            for j in range(1, rows):
                gy = img_rect.top() + img_rect.height() * (j / rows)
                p.drawLine(QPointF(img_rect.left(), gy), QPointF(img_rect.right(), gy))

        # Crop box overlay
        if self._crop_norm is not None:
            cr = self._crop_widget_rect(img_rect)
            # Dim outside crop region
            p.fillRect(QRectF(img_rect.left(), img_rect.top(), img_rect.width(), max(0.0, cr.top() - img_rect.top())), dim_col)
            p.fillRect(QRectF(img_rect.left(), cr.bottom(), img_rect.width(), max(0.0, img_rect.bottom() - cr.bottom())), dim_col)
            p.fillRect(QRectF(img_rect.left(), cr.top(), max(0.0, cr.left() - img_rect.left()), cr.height()), dim_col)
            p.fillRect(QRectF(cr.right(), cr.top(), max(0.0, img_rect.right() - cr.right()), cr.height()), dim_col)

            # Frame border
            border_color = QColor("#38BDF8") if self.editable_crop else QColor("#22C55E")
            p.setPen(QPen(border_color, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(cr)

            if self.editable_crop:
                hs = 6.0
                handle_brush = QBrush(QColor("#FFFFFF"))
                handle_pen = QPen(QColor("#0284C7"), 2)
                p.setBrush(handle_brush)
                p.setPen(handle_pen)
                points = [
                    QPointF(cr.left(), cr.top()),
                    QPointF(cr.center().x(), cr.top()),
                    QPointF(cr.right(), cr.top()),
                    QPointF(cr.right(), cr.center().y()),
                    QPointF(cr.right(), cr.bottom()),
                    QPointF(cr.center().x(), cr.bottom()),
                    QPointF(cr.left(), cr.bottom()),
                    QPointF(cr.left(), cr.center().y()),
                ]
                for pt in points:
                    p.drawRect(QRectF(pt.x() - hs / 2, pt.y() - hs / 2, hs, hs))

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if self._qimage is None:
            return
        delta = event.angleDelta().y()
        if delta > 0:
            self.zoom_by(1.15)
        elif delta < 0:
            self.zoom_by(1.0 / 1.15)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self.reset_view()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._qimage is None:
            return
        pos = event.position()
        img_rect = self._image_draw_rect()
        cr = self._crop_widget_rect(img_rect)

        if event.button() == Qt.MouseButton.MiddleButton:
            self._drag_mode = "pan"
            self._drag_start_pos = pos
            self._drag_start_pan = QPointF(self._pan_offset)
            self.setCursor(self._cursor_for_mode("pan"))
            return

        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._hit_test(pos, cr)
            if hit is not None and self._crop_norm is not None:
                self._drag_mode = hit
                self._drag_start_pos = pos
                self._drag_start_crop = self._crop_norm
                self.setCursor(self._cursor_for_mode(hit))
            else:
                self._drag_mode = "pan"
                self._drag_start_pos = pos
                self._drag_start_pan = QPointF(self._pan_offset)
                self.setCursor(self._cursor_for_mode("pan"))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._qimage is None:
            return
        pos = event.position()
        img_rect = self._image_draw_rect()

        if self._drag_mode is None:
            hit = self._hit_test(pos, self._crop_widget_rect(img_rect))
            self.setCursor(self._cursor_for_mode(hit))
            return

        if self._drag_mode == "pan":
            delta = pos - self._drag_start_pos
            self._pan_offset = self._drag_start_pan + delta
            self.update()
            return

        if self._drag_start_crop is None or img_rect.width() < 2 or img_rect.height() < 2:
            return

        dx = (pos.x() - self._drag_start_pos.x()) / img_rect.width()
        dy = (pos.y() - self._drag_start_pos.y()) / img_rect.height()
        x1, y1, w, h = self._drag_start_crop
        x2, y2 = x1 + w, y1 + h
        m = self.MIN_CROP_NORM

        if self._drag_mode == "move":
            nx1 = max(0.0, min(1.0 - w, x1 + dx))
            ny1 = max(0.0, min(1.0 - h, y1 + dy))
            new_crop = (nx1, ny1, w, h)
        else:
            if "l" in self._drag_mode:
                x1 = max(0.0, min(x2 - m, x1 + dx))
            if "r" in self._drag_mode:
                x2 = min(1.0, max(x1 + m, x2 + dx))
            if "t" in self._drag_mode:
                y1 = max(0.0, min(y2 - m, y1 + dy))
            if "b" in self._drag_mode:
                y2 = min(1.0, max(y1 + m, y2 + dy))
            new_crop = (x1, y1, x2 - x1, y2 - y1)

        self._crop_norm = new_crop
        self.cropBoxChanged.emit(*new_crop)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_mode and self._drag_mode != "pan" and self._crop_norm is not None:
            self.cropBoxCommitted.emit(*self._crop_norm)
        self._drag_mode = None
        self.setCursor(Qt.CursorShape.ArrowCursor)


class DualPreviewWidget(QWidget):
    """Center workspace widget with mode switch: До/После | Редактор рамки | Результат."""

    cropBoxChanged = Signal(float, float, float, float)
    cropBoxCommitted = Signal(float, float, float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._grid_enabled = False
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        bar = QHBoxLayout()
        bar.setContentsMargins(2, 0, 2, 0)

        self.btn_mode_dual = QPushButton("До / После")
        self.btn_mode_dual.setObjectName("tabBtn")
        self.btn_mode_dual.setCheckable(True)
        self.btn_mode_dual.setChecked(True)

        self.btn_mode_crop = QPushButton("Редактор рамки")
        self.btn_mode_crop.setObjectName("tabBtn")
        self.btn_mode_crop.setCheckable(True)

        self.btn_mode_res = QPushButton("Только результат")
        self.btn_mode_res.setObjectName("tabBtn")
        self.btn_mode_res.setCheckable(True)

        for b, mode in ((self.btn_mode_dual, "dual"), (self.btn_mode_crop, "crop"), (self.btn_mode_res, "result")):
            b.clicked.connect(lambda _chk=False, m=mode: self.set_view_mode(m))
            bar.addWidget(b)

        bar.addStretch(1)

        self.btn_grid = QPushButton("Сетка (G)")
        self.btn_grid.setObjectName("tabBtn")
        self.btn_grid.setCheckable(True)
        self.btn_grid.toggled.connect(self.set_grid_enabled)
        bar.addWidget(self.btn_grid)

        self.btn_zoom_out = QPushButton("−")
        self.btn_zoom_out.setFixedWidth(30)
        self.btn_zoom_out.setStyleSheet("padding: 4px 0px; font-weight: 700;")
        self.btn_zoom_out.clicked.connect(lambda: self._zoom(1.0 / 1.2))
        bar.addWidget(self.btn_zoom_out)

        self.btn_zoom_fit = QPushButton("Вписать")
        self.btn_zoom_fit.setStyleSheet("padding: 4px 10px;")
        self.btn_zoom_fit.clicked.connect(self.reset_zoom)
        bar.addWidget(self.btn_zoom_fit)

        self.btn_zoom_in = QPushButton("+")
        self.btn_zoom_in.setFixedWidth(30)
        self.btn_zoom_in.setStyleSheet("padding: 4px 0px; font-weight: 700;")
        self.btn_zoom_in.clicked.connect(lambda: self._zoom(1.2))
        bar.addWidget(self.btn_zoom_in)

        self.lbl_meta = QLabel("")
        self.lbl_meta.setObjectName("sectionHint")
        bar.addWidget(self.lbl_meta)

        layout.addLayout(bar)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.canvas_aligned = DocumentCanvas("Выровненный оригинал (тяните края рамки)", editable_crop=True)
        self.canvas_result = DocumentCanvas("Готовый результат", editable_crop=False)
        self.canvas_result.set_placeholder("Результат обработки появится здесь")

        self.canvas_aligned.cropBoxChanged.connect(self.cropBoxChanged.emit)
        self.canvas_aligned.cropBoxCommitted.connect(self.cropBoxCommitted.emit)

        self.splitter.addWidget(self.canvas_aligned)
        self.splitter.addWidget(self.canvas_result)
        self.splitter.setSizes([500, 500])

        layout.addWidget(self.splitter, 1)

    def set_view_mode(self, mode: str) -> None:
        self.btn_mode_dual.setChecked(mode == "dual")
        self.btn_mode_crop.setChecked(mode == "crop")
        self.btn_mode_res.setChecked(mode == "result")

        if mode == "dual":
            self.canvas_aligned.setVisible(True)
            self.canvas_result.setVisible(True)
            self.splitter.setSizes([500, 500])
        elif mode == "crop":
            self.canvas_aligned.setVisible(True)
            self.canvas_result.setVisible(False)
        else:
            self.canvas_aligned.setVisible(False)
            self.canvas_result.setVisible(True)

    def toggle_grid(self) -> None:
        self.btn_grid.setChecked(not self.btn_grid.isChecked())

    def set_grid_enabled(self, enabled: bool) -> None:
        self._grid_enabled = bool(enabled)
        self.canvas_aligned.set_show_grid(enabled)
        self.canvas_result.set_show_grid(enabled)

    def set_theme(self, theme: str) -> None:
        self.canvas_aligned.set_theme(theme)
        self.canvas_result.set_theme(theme)

    def _zoom(self, factor: float) -> None:
        self.canvas_aligned.zoom_by(factor)
        self.canvas_result.zoom_by(factor)

    def reset_zoom(self) -> None:
        self.canvas_aligned.reset_view()
        self.canvas_result.reset_view()

    def set_images(
        self,
        aligned_bgr: np.ndarray | None,
        output_bgr: np.ndarray | None,
        crop_norm: tuple[float, float, float, float] | None,
        meta_text: str = "",
        reset_view: bool = False,
    ) -> None:
        self.canvas_aligned.set_image(aligned_bgr, reset_view=reset_view)
        self.canvas_aligned.set_crop_box(crop_norm)
        self.canvas_result.set_image(output_bgr, reset_view=reset_view)
        self.lbl_meta.setText(meta_text)
