"""卡尺线图形项：带方向的线段 ROI + 检测结果标注。

坐标使用图像像素坐标（item pos 恒为 0,0），端点手柄/箭头/标注在屏幕上保持
固定像素大小。
"""

from typing import Optional

from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QPolygonF,
)
from PyQt6.QtWidgets import QGraphicsItem, QGraphicsObject

try:
    from algo.caliper import CaliperParams, CaliperResult
except (ImportError, ValueError):
    from ..algo.caliper import CaliperParams, CaliperResult

HANDLE_PX = 9.0
ARROW_LEN_PX = 11.0
EDGE_RADIUS_PX = 4.0
TICK_LEN_PX = 11.0
MIN_LENGTH = 8.0


class CaliperItem(QGraphicsObject):
    """可拖动/可拉伸的卡尺线段，绘制方向箭头与边缘结果。"""

    changed = pyqtSignal(object)
    request_delete = pyqtSignal(object)

    def __init__(
        self,
        start: QPointF,
        end: QPointF,
        params: Optional[CaliperParams] = None,
        label: str = "",
        bounds: Optional[QRectF] = None,
        parent: Optional[QGraphicsItem] = None,
    ):
        super().__init__(parent)
        self._bounds = QRectF(bounds) if bounds is not None else None
        self._start = self._clamp_point(QPointF(start))
        self._end = self._clamp_point(QPointF(end))
        self._params = (params or CaliperParams()).copy()
        self._label = label
        self._result: Optional[CaliperResult] = None

        self._mode: Optional[str] = None
        self._press_pos = QPointF()
        self._start_orig = QPointF(self._start)
        self._end_orig = QPointF(self._end)

        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsFocusable, True)
        self.setAcceptHoverEvents(True)
        self.setZValue(24)

    # ------------------------------------------------------------------
    # 属性
    # ------------------------------------------------------------------
    def start(self) -> QPointF:
        return QPointF(self._start)

    def end(self) -> QPointF:
        return QPointF(self._end)

    def length(self) -> float:
        return QLineF(self._start, self._end).length()

    def midpoint(self) -> QPointF:
        return QPointF(
            (self._start.x() + self._end.x()) * 0.5,
            (self._start.y() + self._end.y()) * 0.5,
        )

    def params(self) -> CaliperParams:
        return self._params.copy()

    def set_params(self, params: CaliperParams):
        self.prepareGeometryChange()
        self._params = params.copy()
        self.update()

    def result(self) -> Optional[CaliperResult]:
        return self._result

    def set_result(self, result: Optional[CaliperResult]):
        self._result = result
        self.update()

    def label(self) -> str:
        return self._label

    def set_label(self, label: str):
        if label == self._label:
            return
        self._label = label
        self.update()

    def on_view_scale_changed(self):
        """视图缩放变化时刷新依赖屏幕像素尺寸的包围盒，避免极端缩放产生重绘残影。"""
        self.prepareGeometryChange()
        self.update()

    # ------------------------------------------------------------------
    # 几何
    # ------------------------------------------------------------------
    def _view_scale(self) -> float:
        scene = self.scene()
        if scene is not None:
            for view in scene.views():
                try:
                    scale = abs(view.transform().m11())
                    if scale > 1e-9:
                        return scale
                except Exception:
                    continue
        return 1.0

    def _px(self, pixels: float) -> float:
        """屏幕像素换算为当前 item 坐标长度。"""
        return pixels / max(self._view_scale(), 1e-6)

    def _handle_size(self) -> float:
        return max(2.0, min(self._px(HANDLE_PX), 60.0))

    def _handle_radius(self) -> float:
        return max(self._handle_size() * 0.75, self._px(7.0))

    def boundingRect(self) -> QRectF:
        rect = QRectF(self._start, self._end).normalized()
        pad = self._handle_size() * 2.0 + 140.0 / max(self._view_scale(), 0.15)
        strip_half = max(1, int(self._params.width)) / 2.0
        pad = max(pad, strip_half + 6.0)
        return rect.adjusted(-pad, -pad, pad, pad)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.moveTo(self._start)
        path.lineTo(self._end)
        stroker = QPainterPathStroker()
        stroker.setWidth(max(self._px(10.0), 2.0))
        shape = stroker.createStroke(path)
        shape.setFillRule(Qt.FillRule.WindingFill)
        radius = self._handle_radius()
        shape.addEllipse(self._start, radius, radius)
        shape.addEllipse(self._end, radius, radius)
        return shape

    def hit_test(self, pos: QPointF) -> bool:
        if self.length() < 1e-6:
            return False
        if (
            QLineF(pos, self._start).length() <= self._handle_radius()
            or QLineF(pos, self._end).length() <= self._handle_radius()
        ):
            return True
        tolerance = max(self._handle_size(), self._px(6.0))
        return self._dist_to_segment(pos) <= tolerance

    def _dist_to_segment(self, pos: QPointF) -> float:
        ax, ay = self._start.x(), self._start.y()
        bx, by = self._end.x(), self._end.y()
        px, py = pos.x(), pos.y()
        dx, dy = bx - ax, by - ay
        denom = dx * dx + dy * dy
        if denom <= 1e-12:
            return ((px - ax) ** 2 + (py - ay) ** 2) ** 0.5
        t = ((px - ax) * dx + (py - ay) * dy) / denom
        t = min(1.0, max(0.0, t))
        cx, cy = ax + t * dx, ay + t * dy
        return ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5

    def _clamp_point(self, point: QPointF) -> QPointF:
        bounds = self._bounds
        if bounds is None:
            return QPointF(point)
        return QPointF(
            min(max(point.x(), bounds.left()), bounds.right()),
            min(max(point.y(), bounds.top()), bounds.bottom()),
        )

    # ------------------------------------------------------------------
    # 绘制
    # ------------------------------------------------------------------
    def paint(self, painter: QPainter, option, widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        selected = self.isSelected()
        color = QColor(255, 190, 0) if selected else QColor(0, 210, 130)
        scale = max(self._view_scale(), 1e-6)

        length = self.length()
        ux = uy = nx = ny = 0.0
        if length > 1e-6:
            ux = (self._end.x() - self._start.x()) / length
            uy = (self._end.y() - self._start.y()) / length
            nx, ny = -uy, ux

        # 投影条带区域（宽 > 1 时显示；多分区时同步绘制子条带分割线）
        strip_width = max(1, int(self._params.width))
        sample_count = min(strip_width, max(1, int(getattr(self._params, "sample_count", 1))))
        if strip_width > 1 and length > 1e-6:
            half = strip_width / 2.0
            band = QPolygonF(
                [
                    QPointF(self._start.x() + nx * half, self._start.y() + ny * half),
                    QPointF(self._start.x() - nx * half, self._start.y() - ny * half),
                    QPointF(self._end.x() - nx * half, self._end.y() - ny * half),
                    QPointF(self._end.x() + nx * half, self._end.y() + ny * half),
                ]
            )
            band_fill = QColor(color)
            band_fill.setAlpha(30)
            band_edge = QColor(color)
            band_edge.setAlpha(110)
            band_pen = QPen(band_edge, 1.0)
            band_pen.setCosmetic(True)
            band_pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(band_pen)
            painter.setBrush(QBrush(band_fill))
            painter.drawPolygon(band)

            if sample_count > 1:
                div_color = QColor(200, 210, 225, 130)
                div_pen = QPen(div_color, 1.0)
                div_pen.setCosmetic(True)
                div_pen.setStyle(Qt.PenStyle.DotLine)
                painter.setPen(div_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                base_rows, rem = divmod(strip_width, sample_count)
                row_cursor = 0
                for idx in range(sample_count - 1):
                    row_cursor += base_rows + (1 if idx < rem else 0)
                    offset = -half + row_cursor
                    p_a = QPointF(self._start.x() + nx * offset, self._start.y() + ny * offset)
                    p_b = QPointF(self._end.x() + nx * offset, self._end.y() + ny * offset)
                    painter.drawLine(QLineF(p_a, p_b))

        # 主线
        line_pen = QPen(color, 1.7)
        line_pen.setCosmetic(True)
        painter.setPen(line_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawLine(QLineF(self._start, self._end))

        # 方向箭头（终点处）
        if length > 1e-6:
            arrow_len = min(self._px(ARROW_LEN_PX), max(length * 0.4, 1e-6))
            wing = arrow_len * 0.5
            base_x = self._end.x() - ux * arrow_len
            base_y = self._end.y() - uy * arrow_len
            left = QPointF(base_x - nx * wing, base_y - ny * wing)
            right = QPointF(base_x + nx * wing, base_y + ny * wing)
            painter.drawLine(QLineF(self._end, left))
            painter.drawLine(QLineF(self._end, right))

        # 端点手柄
        handle_size = self._handle_size()
        handle_pen = QPen(color, 1.2)
        handle_pen.setCosmetic(True)
        painter.setPen(handle_pen)
        painter.setBrush(QBrush(QColor(255, 255, 255, 235)))
        for point in (self._start, self._end):
            painter.drawRect(
                QRectF(
                    point.x() - handle_size / 2.0,
                    point.y() - handle_size / 2.0,
                    handle_size,
                    handle_size,
                )
            )

        # 检测到的边缘
        result = self._result
        if result is not None:
            candidate_color = QColor(255, 235, 120)
            candidate_pen = QPen(candidate_color, 1.2)
            candidate_pen.setCosmetic(True)
            painter.setPen(candidate_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            radius = self._px(3.2)
            for edge in result.candidates:
                point = QPointF(edge.x, edge.y)
                painter.drawEllipse(point, radius, radius)

            selected_color = QColor(255, 78, 78)
            selected_pen = QPen(selected_color, 1.8)
            selected_pen.setCosmetic(True)
            painter.setPen(selected_pen)
            painter.setBrush(QBrush(selected_color))
            tick_half = self._px(TICK_LEN_PX) / 2.0
            if length > 1e-6:
                for edge in result.selected:
                    point = QPointF(edge.x, edge.y)
                    painter.drawLine(
                        QLineF(
                            point.x() - nx * tick_half,
                            point.y() - ny * tick_half,
                            point.x() + nx * tick_half,
                            point.y() + ny * tick_half,
                        )
                    )
                    painter.drawEllipse(point, self._px(EDGE_RADIUS_PX), self._px(EDGE_RADIUS_PX))

            pairs_to_draw = (
                [strip.selected_pair for strip in result.strips if strip.selected_pair is not None]
                if result.sample_count > 1
                else ([result.selected_pair] if result.selected_pair is not None else [])
            )
            if pairs_to_draw:
                pair_pen = QPen(QColor(0, 220, 255), 1.4)
                pair_pen.setCosmetic(True)
                pair_pen.setStyle(Qt.PenStyle.DashLine)
                cross_r = self._px(4.5)
                cross_pen = QPen(QColor(0, 220, 255), 1.4)
                cross_pen.setCosmetic(True)
                for pair in pairs_to_draw:
                    p1 = QPointF(pair.edge1.x, pair.edge1.y)
                    p2 = QPointF(pair.edge2.x, pair.edge2.y)
                    painter.setPen(pair_pen)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawLine(QLineF(p1, p2))
                    center = QPointF(pair.center_x, pair.center_y)
                    painter.setPen(cross_pen)
                    painter.drawEllipse(center, cross_r, cross_r)
                    painter.drawLine(
                        QLineF(center.x() - cross_r * 1.8, center.y(),
                               center.x() + cross_r * 1.8, center.y())
                    )
                    painter.drawLine(
                        QLineF(center.x(), center.y() - cross_r * 1.8,
                               center.x(), center.y() + cross_r * 1.8)
                    )

        # 文字（屏幕坐标，不随缩放变形）
        self._draw_texts(painter, scale, color, selected)

    def _draw_texts(
        self, painter: QPainter, scale: float, color: QColor, selected: bool
    ):
        transform = painter.worldTransform()
        painter.save()
        painter.resetTransform()

        font = QFont("Consolas")
        font.setPixelSize(12)
        painter.setFont(font)
        label_pen = QPen(color)
        painter.setPen(label_pen)

        label = self._label or "Caliper"
        anchor = transform.map(self._start)
        painter.drawText(anchor + QPointF(7.0, -8.0), label)

        result = self._result
        if result is not None:
            if result.selected and selected:
                if result.sample_count > 1:
                    if result.pairs:
                        avg_w = sum(p.width for p in result.pairs) / len(result.pairs)
                        info = f"{result.found_sample_count}/{result.sample_count} W均={avg_w:.2f}"
                        painter.setPen(QPen(QColor(0, 220, 255)))
                    else:
                        info = f"命中 {result.found_sample_count}/{result.sample_count} ({len(result.selected)}边)"
                        painter.setPen(QPen(QColor(255, 130, 130)))
                    mid_anchor = transform.map(self.midpoint())
                    painter.drawText(mid_anchor + QPointF(8.0, -10.0), info)
                elif result.selected_pair is not None:
                    pair = result.selected_pair
                    center_anchor = transform.map(
                        QPointF(pair.center_x, pair.center_y)
                    )
                    info = (
                        f"W={pair.width:.2f} "
                        f"({pair.center_x:.1f}, {pair.center_y:.1f})"
                    )
                    painter.setPen(QPen(QColor(0, 220, 255)))
                    painter.drawText(center_anchor + QPointF(8.0, -10.0), info)
                else:
                    edge = result.selected[0]
                    edge_anchor = transform.map(QPointF(edge.x, edge.y))
                    info = f"({edge.x:.1f}, {edge.y:.1f}) dG={edge.strength:.1f}"
                    painter.setPen(QPen(QColor(255, 130, 130)))
                    painter.drawText(edge_anchor + QPointF(8.0, -9.0), info)
            elif not result.found:
                painter.setPen(QPen(QColor(255, 120, 120)))
                painter.drawText(anchor + QPointF(7.0, 8.0 + 12.0), result.message)

        painter.restore()

    # ------------------------------------------------------------------
    # 交互
    # ------------------------------------------------------------------
    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self.update()
        return super().itemChange(change, value)

    def hoverMoveEvent(self, event):
        near = (
            QLineF(event.pos(), self._start).length() <= self._handle_radius()
            or QLineF(event.pos(), self._end).length() <= self._handle_radius()
        )
        self.setCursor(
            Qt.CursorShape.PointingHandCursor
            if near
            else Qt.CursorShape.SizeAllCursor
        )
        super().hoverMoveEvent(event)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        scene = self.scene()
        if scene is not None:
            scene.clearSelection()
        self.setSelected(True)
        self.setFocus(Qt.FocusReason.MouseFocusReason)

        pos = event.pos()
        radius = self._handle_radius()
        d_start = QLineF(pos, self._start).length()
        d_end = QLineF(pos, self._end).length()
        if d_start <= radius and d_start <= d_end:
            self._mode = "start"
        elif d_end <= radius:
            self._mode = "end"
        else:
            self._mode = "move"
        self._press_pos = QPointF(pos)
        self._start_orig = QPointF(self._start)
        self._end_orig = QPointF(self._end)
        event.accept()

    def _enforce_min_length(
        self, moving: QPointF, fixed: QPointF, fallback_moving: QPointF
    ) -> QPointF:
        """拖动端点时保持线段长度不小于 MIN_LENGTH，防止起终点重合锁死。"""
        dx = moving.x() - fixed.x()
        dy = moving.y() - fixed.y()
        dist = (dx * dx + dy * dy) ** 0.5
        if dist >= MIN_LENGTH:
            return moving
        if dist > 1e-6:
            ux, uy = dx / dist, dy / dist
        else:
            fdx = fallback_moving.x() - fixed.x()
            fdy = fallback_moving.y() - fixed.y()
            fdist = (fdx * fdx + fdy * fdy) ** 0.5
            if fdist <= 1e-6:
                return QPointF(fallback_moving)
            ux, uy = fdx / fdist, fdy / fdist
        candidate = self._clamp_point(
            QPointF(fixed.x() + ux * MIN_LENGTH, fixed.y() + uy * MIN_LENGTH)
        )
        if QLineF(candidate, fixed).length() < MIN_LENGTH - 1e-3:
            return QPointF(fallback_moving)
        return candidate

    def mouseMoveEvent(self, event):
        if self._mode is None:
            super().mouseMoveEvent(event)
            return
        delta = event.pos() - self._press_pos
        if self._mode == "start":
            new_end = QPointF(self._end_orig)
            raw_start = self._clamp_point(self._start_orig + delta)
            new_start = self._enforce_min_length(raw_start, new_end, self._start)
        elif self._mode == "end":
            new_start = QPointF(self._start_orig)
            raw_end = self._clamp_point(self._end_orig + delta)
            new_end = self._enforce_min_length(raw_end, new_start, self._end)
        else:
            dx, dy = self._clamped_shift(delta.x(), delta.y())
            new_start = QPointF(self._start_orig.x() + dx, self._start_orig.y() + dy)
            new_end = QPointF(self._end_orig.x() + dx, self._end_orig.y() + dy)

        if new_start != self._start or new_end != self._end:
            self.prepareGeometryChange()
            self._start = new_start
            self._end = new_end
            self.update()
            self.changed.emit(self)
        event.accept()

    def _clamped_shift(self, dx: float, dy: float):
        bounds = self._bounds
        if bounds is None:
            return dx, dy
        s, e = self._start_orig, self._end_orig
        min_dx = max(bounds.left() - s.x(), bounds.left() - e.x())
        max_dx = min(bounds.right() - s.x(), bounds.right() - e.x())
        min_dy = max(bounds.top() - s.y(), bounds.top() - e.y())
        max_dy = min(bounds.bottom() - s.y(), bounds.bottom() - e.y())
        dx = min(max(dx, min_dx), max_dx)
        dy = min(max(dy, min_dy), max_dy)
        return dx, dy

    def mouseReleaseEvent(self, event):
        if self._mode is not None:
            self._mode = None
            self.changed.emit(self)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.request_delete.emit(self)
            event.accept()
            return
        super().keyPressEvent(event)
