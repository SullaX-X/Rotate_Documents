from __future__ import annotations

import math

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QWheelEvent,
)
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


def _point_dist(a: QPointF, b: QPointF) -> float:
    return math.hypot(a.x() - b.x(), a.y() - b.y())


def _is_valid_convex_quad(pts: list[list[float]]) -> bool:
    if len(pts) != 4:
        return False
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    area = float(cv2.contourArea(arr))
    if area < 0.01:
        return False
    return bool(cv2.isContourConvex(arr))


class DocumentCanvas(QWidget):
    """Zoomable, pannable document canvas with interactive 4-corner trapezoid editor."""

    quadChanged = Signal(object)  # list[list[float]] of 4 [x, y] points normalized [0..1]
    quadCommitted = Signal(object)

    CORNER_HIT_PX = 14.0
    EDGE_HIT_PX = 11.0

    def __init__(self, title: str = "", editable_quad: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.title = title
        self.editable_quad = editable_quad
        self._qimage: QImage | None = None
        self._quad_norm: list[list[float]] | None = None
        self._show_grid: bool = False
        self._theme: str = "dark"
        self._zoom: float = 1.0
        self._pan_offset = QPointF(0.0, 0.0)
        self._placeholder: str = "Выберите папку или перетащите сканы сюда"

        # Interaction state
        # drag_mode: None | "pan" | "move" | ("corner", i) | ("edge", i)
        self._drag_mode: object = None
        self._hover_target: object = None
        self._drag_start_pos = QPointF()
        self._drag_start_quad: list[list[float]] | None = None
        self._drag_start_pan = QPointF()

        self.setMouseTracking(True)
        self.setMinimumSize(220, 220)

    def set_image(self, img_bgr: np.ndarray | None, reset_view: bool = False) -> None:
        self._qimage = bgr_to_qimage(img_bgr) if img_bgr is not None else None
        if reset_view:
            self._zoom = 1.0
            self._pan_offset = QPointF(0.0, 0.0)
        self.update()

    def set_quad(self, quad_norm: list[list[float]] | None) -> None:
        self._quad_norm = [[float(p[0]), float(p[1])] for p in quad_norm] if quad_norm and len(quad_norm) == 4 else None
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
        pad = 14.0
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

    def _quad_widget_points(self, img_rect: QRectF) -> list[QPointF]:
        if not self._quad_norm or img_rect.isEmpty():
            return []
        return [
            QPointF(img_rect.x() + p[0] * img_rect.width(), img_rect.y() + p[1] * img_rect.height())
            for p in self._quad_norm
        ]

    def _hit_test(self, pos: QPointF, img_rect: QRectF) -> object:
        if not self.editable_quad:
            return None
        pts = self._quad_widget_points(img_rect)
        if len(pts) != 4:
            return None
        # 1. Check 4 corner circles first
        for i, pt in enumerate(pts):
            if _point_dist(pos, pt) <= self.CORNER_HIT_PX:
                return ("corner", i)
        # 2. Check 4 edge midpoints (top=0->1, right=1->2, bottom=2->3, left=3->0)
        for i in range(4):
            a = pts[i]
            b = pts[(i + 1) % 4]
            mid = QPointF((a.x() + b.x()) * 0.5, (a.y() + b.y()) * 0.5)
            if _point_dist(pos, mid) <= self.EDGE_HIT_PX + 3.0:
                return ("edge", i)
        # 3. Check inside polygon
        if QPolygonF(pts).containsPoint(pos, Qt.FillRule.OddEvenFill):
            return "move"
        return None

    def _cursor_for_target(self, target: object) -> Qt.CursorShape:
        if isinstance(target, tuple):
            kind, idx = target
            if kind == "corner":
                return Qt.CursorShape.CrossCursor
            if kind == "edge":
                return Qt.CursorShape.SizeVerCursor if idx in (0, 2) else Qt.CursorShape.SizeHorCursor
        if target == "move":
            return Qt.CursorShape.SizeAllCursor
        if target == "pan":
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
        dim_col = QColor(15, 23, 42, 92) if is_light else QColor(0, 0, 0, 132)

        p.fillRect(self.rect(), bg_color)
        p.setPen(QPen(border_col, 1))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))

        if self.title:
            p.setPen(title_col)
            p.drawText(
                QRectF(10, 4, self.width() - 20, 18),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                self.title,
            )

        if self._qimage is None or self._qimage.isNull():
            p.setPen(placeholder_col)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._placeholder)
            return

        img_rect = self._image_draw_rect()
        p.fillRect(img_rect.translated(3, 3), shadow_col)
        p.drawImage(img_rect, self._qimage)

        # Alignment grid overlay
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

        # 4-corner trapezoid overlay (works for any convex polygon!)
        pts = self._quad_widget_points(img_rect)
        if len(pts) == 4:
            poly = QPolygonF(pts)
            outer_path = QPainterPath()
            outer_path.addRect(img_rect)
            inner_path = QPainterPath()
            inner_path.addPolygon(poly)
            inner_path.closeSubpath()
            mask_path = outer_path.subtracted(inner_path)
            p.fillPath(mask_path, dim_col)

            edge_color = QColor("#0284C7") if is_light else QColor("#38BDF8")
            p.setPen(QPen(edge_color, 2.2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolygon(poly)

            if self.editable_quad:
                # 4 midpoint edge handles (move edge cleanly)
                for i in range(4):
                    a = pts[i]
                    b = pts[(i + 1) % 4]
                    mid = QPointF((a.x() + b.x()) * 0.5, (a.y() + b.y()) * 0.5)
                    hovered = self._hover_target == ("edge", i) or self._drag_mode == ("edge", i)
                    hs = 8.0 if hovered else 6.0
                    p.setBrush(QBrush(QColor("#38BDF8") if hovered else QColor("#FFFFFF")))
                    p.setPen(QPen(QColor("#0284C7"), 1.8))
                    p.drawRect(QRectF(mid.x() - hs / 2, mid.y() - hs / 2, hs, hs))

                # 4 prominent circular corner handles (drag to form trapezoid)
                font = QFont(self.font())
                font.setPointSize(8)
                font.setBold(True)
                p.setFont(font)
                for i, pt in enumerate(pts):
                    hovered = self._hover_target == ("corner", i) or self._drag_mode == ("corner", i)
                    rad = 9.0 if hovered else 7.0
                    p.setBrush(QBrush(QColor("#0EA5E9") if hovered else QColor("#FFFFFF")))
                    p.setPen(QPen(QColor("#0369A1"), 2.2))
                    p.drawEllipse(pt, rad, rad)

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

        if event.button() == Qt.MouseButton.MiddleButton:
            self._drag_mode = "pan"
            self._drag_start_pos = pos
            self._drag_start_pan = QPointF(self._pan_offset)
            self.setCursor(self._cursor_for_target("pan"))
            return

        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._hit_test(pos, img_rect)
            if hit is not None and self._quad_norm is not None:
                self._drag_mode = hit
                self._drag_start_pos = pos
                self._drag_start_quad = [[p[0], p[1]] for p in self._quad_norm]
                self.setCursor(self._cursor_for_target(hit))
            else:
                self._drag_mode = "pan"
                self._drag_start_pos = pos
                self._drag_start_pan = QPointF(self._pan_offset)
                self.setCursor(self._cursor_for_target("pan"))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._qimage is None:
            return
        pos = event.position()
        img_rect = self._image_draw_rect()

        if self._drag_mode is None:
            hit = self._hit_test(pos, img_rect)
            if hit != self._hover_target:
                self._hover_target = hit
                self.update()
            self.setCursor(self._cursor_for_target(hit))
            return

        if self._drag_mode == "pan":
            delta = pos - self._drag_start_pos
            self._pan_offset = self._drag_start_pan + delta
            self.update()
            return

        if self._drag_start_quad is None or img_rect.width() < 2 or img_rect.height() < 2:
            return

        dx = (pos.x() - self._drag_start_pos.x()) / img_rect.width()
        dy = (pos.y() - self._drag_start_pos.y()) / img_rect.height()
        cand = [[p[0], p[1]] for p in self._drag_start_quad]

        if self._drag_mode == "move":
            xs = [p[0] for p in cand]
            ys = [p[1] for p in cand]
            dx_c = max(-min(xs), min(1.0 - max(xs), dx))
            dy_c = max(-min(ys), min(1.0 - max(ys), dy))
            cand = [[p[0] + dx_c, p[1] + dy_c] for p in cand]
        elif isinstance(self._drag_mode, tuple):
            kind, idx = self._drag_mode
            if kind == "corner":
                cand[idx][0] = max(0.0, min(1.0, cand[idx][0] + dx))
                cand[idx][1] = max(0.0, min(1.0, cand[idx][1] + dy))
            elif kind == "edge":
                i1, i2 = idx, (idx + 1) % 4
                cand[i1][0] = max(0.0, min(1.0, cand[i1][0] + dx))
                cand[i1][1] = max(0.0, min(1.0, cand[i1][1] + dy))
                cand[i2][0] = max(0.0, min(1.0, cand[i2][0] + dx))
                cand[i2][1] = max(0.0, min(1.0, cand[i2][1] + dy))

        if _is_valid_convex_quad(cand):
            self._quad_norm = cand
            self.quadChanged.emit([[p[0], p[1]] for p in cand])
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_mode and self._drag_mode != "pan" and self._quad_norm is not None:
            self.quadCommitted.emit([[p[0], p[1]] for p in self._quad_norm])
        self._drag_mode = None
        self.setCursor(Qt.CursorShape.ArrowCursor)


class DualPreviewWidget(QWidget):
    """Center workspace widget with mode switch: До/После | Редактор трапеции | Результат."""

    quadChanged = Signal(object)
    quadCommitted = Signal(object)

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

        self.btn_mode_crop = QPushButton("Редактор краёв")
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
        self.canvas_aligned = DocumentCanvas("Оригинал (тяните 4 угла — трапеция)", editable_quad=True)
        self.canvas_result = DocumentCanvas("Готовый результат", editable_quad=False)
        self.canvas_result.set_placeholder("Результат обработки появится здесь")

        self.canvas_aligned.quadChanged.connect(self.quadChanged.emit)
        self.canvas_aligned.quadCommitted.connect(self.quadCommitted.emit)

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
        source_bgr: np.ndarray | None,
        output_bgr: np.ndarray | None,
        quad_norm: list[list[float]] | None,
        meta_text: str = "",
        reset_view: bool = False,
    ) -> None:
        self.canvas_aligned.set_image(source_bgr, reset_view=reset_view)
        self.canvas_aligned.set_quad(quad_norm)
        self.canvas_result.set_image(output_bgr, reset_view=reset_view)
        self.lbl_meta.setText(meta_text)
