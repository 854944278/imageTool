"""
Draggable / resizable ROI rectangle for manual QR region selection.

The item lives in *image pixel coordinates* (its pos() stays at the origin and
rect() is the image-space rectangle), so zooming and panning never shift it.
Handle sizes are compensated by the current view scale so they keep a constant
on-screen size.
"""

from typing import Optional

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QGraphicsItem, QGraphicsObject

HANDLE_PX = 8.0
MIN_SIZE = 8.0


class QRRoiItem(QGraphicsObject):
    """Selectable image-space ROI box with 8 resize handles."""

    changed = pyqtSignal()
    request_decode = pyqtSignal(object)
    request_delete = pyqtSignal(object)

    def __init__(
        self,
        rect: QRectF,
        label: str = "",
        bounds: Optional[QRectF] = None,
        parent: Optional[QGraphicsItem] = None,
    ):
        super().__init__(parent)
        self._rect = QRectF(rect).normalized()
        self._bounds = QRectF(bounds) if bounds is not None else None
        self._label = label
        self._mode: Optional[str] = None
        self._active_handle = -1
        self._press_pos = QPointF()
        self._start_rect = QRectF()

        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsFocusable, True)
        self.setAcceptHoverEvents(True)
        self.setZValue(20)

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    def rect(self) -> QRectF:
        return QRectF(self._rect)

    def set_rect(self, rect: QRectF):
        new_rect = self._clamp(QRectF(rect).normalized())
        if new_rect == self._rect:
            return
        self.prepareGeometryChange()
        self._rect = new_rect
        self.update()
        self.changed.emit()

    def set_label(self, label: str):
        if label == self._label:
            return
        self._label = label
        self.update()

    def label(self) -> str:
        return self._label

    def boundingRect(self) -> QRectF:
        pad = self._handle_size() + 8.0
        return self._rect.adjusted(-pad, -pad, pad, pad)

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

    def _handle_size(self) -> float:
        scale = max(1e-6, self._view_scale())
        return max(2.0, min(HANDLE_PX / scale, 40.0))

    def _handle_rects(self, handle_size: float):
        r = self._rect
        cx, cy = r.center().x(), r.center().y()
        points = [
            QPointF(r.left(), r.top()),
            QPointF(cx, r.top()),
            QPointF(r.right(), r.top()),
            QPointF(r.right(), cy),
            QPointF(r.right(), r.bottom()),
            QPointF(cx, r.bottom()),
            QPointF(r.left(), r.bottom()),
            QPointF(r.left(), cy),
        ]
        half = handle_size / 2.0
        return [
            QRectF(p.x() - half, p.y() - half, handle_size, handle_size) for p in points
        ]

    def _handle_at(self, pos: QPointF, handle_size: float) -> int:
        for index, rect in enumerate(self._handle_rects(handle_size)):
            if rect.contains(pos):
                return index
        return -1

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def paint(self, painter: QPainter, option, widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        color = QColor(255, 190, 0) if self.isSelected() else QColor(0, 210, 130)
        outline = QPen(color, 1.6)
        outline.setCosmetic(True)
        fill = QColor(color)
        fill.setAlpha(26)
        painter.setPen(outline)
        painter.setBrush(QBrush(fill))
        painter.drawRect(self._rect)

        handle_size = self._handle_size()
        handle_pen = QPen(color, 1.2)
        handle_pen.setCosmetic(True)
        painter.setPen(handle_pen)
        painter.setBrush(QBrush(QColor(255, 255, 255, 235)))
        for rect in self._handle_rects(handle_size):
            painter.drawRect(rect)

        if self._label:
            transform = painter.worldTransform()
            anchor = transform.map(QPointF(self._rect.left(), self._rect.top()))
            painter.save()
            painter.resetTransform()
            font = QFont("Consolas")
            font.setPixelSize(12)
            painter.setFont(font)
            label_pen = QPen(color)
            painter.setPen(label_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawText(anchor + QPointF(0.0, -5.0), self._label)
            painter.restore()

    # ------------------------------------------------------------------
    # Interaction
    # ------------------------------------------------------------------
    def hoverMoveEvent(self, event):
        index = self._handle_at(event.pos(), self._handle_size())
        if index in (0, 4):
            cursor = Qt.CursorShape.SizeFDiagCursor
        elif index in (2, 6):
            cursor = Qt.CursorShape.SizeBDiagCursor
        elif index in (1, 5):
            cursor = Qt.CursorShape.SizeVerCursor
        elif index in (3, 7):
            cursor = Qt.CursorShape.SizeHorCursor
        else:
            cursor = Qt.CursorShape.SizeAllCursor
        self.setCursor(cursor)
        super().hoverMoveEvent(event)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        self.setSelected(True)
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        index = self._handle_at(event.pos(), self._handle_size())
        self._press_pos = event.pos()
        self._start_rect = QRectF(self._rect)
        if index >= 0:
            self._mode = "resize"
            self._active_handle = index
        else:
            self._mode = "move"
            self._active_handle = -1
        event.accept()

    def mouseMoveEvent(self, event):
        if self._mode is None:
            super().mouseMoveEvent(event)
            return
        delta = event.pos() - self._press_pos
        if self._mode == "move":
            new_rect = self._clamp(self._start_rect.translated(delta))
        else:
            new_rect = self._resize(self._start_rect, self._active_handle, delta)
            new_rect = self._clamp(new_rect)
        if new_rect != self._rect:
            self.prepareGeometryChange()
            self._rect = new_rect
            self.update()
            self.changed.emit()
        event.accept()

    def mouseReleaseEvent(self, event):
        if self._mode is not None:
            self._mode = None
            self._active_handle = -1
            self.changed.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        self.request_decode.emit(self)
        event.accept()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.request_delete.emit(self)
            event.accept()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _resize(base: QRectF, handle: int, delta: QPointF) -> QRectF:
        left, top = base.left(), base.top()
        right, bottom = base.right(), base.bottom()
        if handle in (0, 6, 7):
            left += delta.x()
        if handle in (2, 3, 4):
            right += delta.x()
        if handle in (0, 1, 2):
            top += delta.y()
        if handle in (4, 5, 6):
            bottom += delta.y()

        if abs(right - left) < MIN_SIZE or abs(bottom - top) < MIN_SIZE:
            return QRectF(base)
        return QRectF(QPointF(left, top), QPointF(right, bottom)).normalized()

    def _clamp(self, rect: QRectF) -> QRectF:
        result = QRectF(rect)
        bounds = self._bounds
        if bounds is None:
            return result
        if result.width() > bounds.width():
            result.setWidth(bounds.width())
        if result.height() > bounds.height():
            result.setHeight(bounds.height())
        if result.left() < bounds.left():
            result.moveLeft(bounds.left())
        if result.top() < bounds.top():
            result.moveTop(bounds.top())
        if result.right() > bounds.right():
            result.moveRight(bounds.right())
        if result.bottom() > bounds.bottom():
            result.moveBottom(bounds.bottom())
        return result
