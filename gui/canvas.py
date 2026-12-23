"""
Interactive Image Canvas based on QGraphicsView.
Provides smooth zooming, panning, and real-time mouse pixel inspection.
"""

from typing import Optional, Dict, Any
import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal, QPointF, QRectF, QLineF
from PyQt6.QtGui import (
    QPainter,
    QPixmap,
    QWheelEvent,
    QMouseEvent,
    QCursor,
    QColor,
    QBrush,
    QPen,
    QPolygonF,
)
from PyQt6.QtWidgets import (
    QGraphicsView,
    QGraphicsScene,
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsRectItem,
    QGraphicsSimpleTextItem,
    QGraphicsLineItem,
    QGraphicsItem,
    QWidget,
)

try:
    from utils.io_utils import cv_to_qpixmap, get_pixel_info
except (ImportError, ValueError):
    from ..utils.io_utils import cv_to_qpixmap, get_pixel_info

try:
    from .qr_roi_item import QRRoiItem
except (ImportError, ValueError):
    from qr_roi_item import QRRoiItem

try:
    from .caliper_item import CaliperItem
except (ImportError, ValueError):
    from caliper_item import CaliperItem

MIN_ROI_SIZE = 8.0
MIN_CALIPER_LENGTH = 8.0


class ImageCanvas(QGraphicsView):
    """
    High-performance QGraphicsView canvas supporting:
    - Mouse wheel zoom centered on cursor
    - Middle-click or Left-drag panning
    - Accurate pixel coordinate mapping and hover inspection signal
    """

    pixel_hovered = pyqtSignal(dict)  # Emits pixel info dictionary
    pixel_left = pyqtSignal()          # Emits when mouse leaves image
    zoom_changed = pyqtSignal(float)   # Emits current zoom factor (1.0 = 100%)
    roi_changed = pyqtSignal()         # Emits when any ROI box is added/moved/resized
    roi_decode_requested = pyqtSignal(object)  # Emits the QRRoiItem to decode
    roi_mode_changed = pyqtSignal(bool)        # Emits when ROI selection mode toggles
    caliper_changed = pyqtSignal()             # 卡尺列表增删/清空
    caliper_item_changed = pyqtSignal(object)  # 单个卡尺几何移动/拉伸
    caliper_selection_changed = pyqtSignal(object)  # 当前选中的 CaliperItem 或 None
    caliper_mode_changed = pyqtSignal(bool)    # 卡尺绘制模式切换

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)

        self._cv_image: Optional[np.ndarray] = None
        self._current_zoom: float = 1.0
        self._min_zoom: float = 0.02
        self._max_zoom: float = 50.0

        # Panning state
        self._is_panning: bool = False
        self._pan_start_pos = QPointF()

        # Manual ROI selection state
        self._roi_mode: bool = False
        self._roi_items: list = []
        self._result_items: list = []
        self._draft_started: bool = False
        self._draft_origin = QPointF()
        self._draft_rect: Optional[QRectF] = None
        self._draft_item: Optional[QGraphicsRectItem] = None
        self._init_draft_item()

        # Caliper state
        self._caliper_mode: bool = False
        self._caliper_items: list = []
        self._draft_caliper_started: bool = False
        self._draft_caliper_origin = QPointF()
        self._draft_caliper_line: Optional[QGraphicsLineItem] = None
        self._init_caliper_draft_item()
        # MainWindow 注入：返回新卡尺应继承的参数（可选）
        self.caliper_params_factory = None
        self._scene.selectionChanged.connect(self._on_scene_selection_changed)

        # Canvas styling & optimizations
        self.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        # Background grid pattern for transparency / dark viewer feel
        self.setBackgroundBrush(QBrush(QColor(30, 30, 32)))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)

        # Cursor
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_image(self, img: Optional[np.ndarray], fit_view: bool = False):
        """Set or update the displayed OpenCV image."""
        # 尺寸变化说明整张图被替换（打开新图 / 撤销 / 应用），旧选区与标注已失效
        if img is None:
            self.clear_rois()
            self.clear_results()
            self.clear_calipers()
        else:
            new_size = (int(img.shape[1]), int(img.shape[0]))
            old_size = None
            if self._cv_image is not None and getattr(self._cv_image, "ndim", 0) >= 2:
                old_size = (int(self._cv_image.shape[1]), int(self._cv_image.shape[0]))
            if old_size is not None and old_size != new_size:
                self.clear_rois()
                self.clear_results()
                self.clear_calipers()

        self._cv_image = img
        if img is None:
            self._pixmap_item.setPixmap(QPixmap())
            self._scene.setSceneRect(QRectF())
            self.pixel_left.emit()
            return

        pixmap = cv_to_qpixmap(img)
        self._pixmap_item.setPixmap(pixmap)
        self._scene.setSceneRect(QRectF(pixmap.rect()))

        if fit_view:
            self.fit_to_window()

    def get_cv_image(self) -> Optional[np.ndarray]:
        return self._cv_image

    def fit_to_window(self):
        """Scale and center image to fit within the viewport."""
        if self._pixmap_item.pixmap().isNull():
            return
        self.resetTransform()
        rect = self._pixmap_item.boundingRect()
        if rect.isEmpty():
            return
        
        view_rect = self.viewport().rect()
        if view_rect.width() <= 0 or view_rect.height() <= 0:
            return

        x_ratio = view_rect.width() / rect.width()
        y_ratio = view_rect.height() / rect.height()
        scale_val = min(x_ratio, y_ratio) * 0.95

        self.scale(scale_val, scale_val)
        self._current_zoom = scale_val
        self._notify_calipers_scale_changed()
        self.centerOn(self._pixmap_item)
        self.zoom_changed.emit(self._current_zoom)

    def reset_zoom(self):
        """Reset view to 100% 1:1 pixel zoom."""
        if self._pixmap_item.pixmap().isNull():
            return
        self.resetTransform()
        self._current_zoom = 1.0
        self._notify_calipers_scale_changed()
        self.centerOn(self._pixmap_item)
        self.zoom_changed.emit(self._current_zoom)

    def zoom_in(self, factor: float = 1.25):
        self._apply_zoom(factor)

    def zoom_out(self, factor: float = 0.8):
        self._apply_zoom(factor)

    def _apply_zoom(self, factor: float):
        new_zoom = self._current_zoom * factor
        if self._min_zoom <= new_zoom <= self._max_zoom:
            self.scale(factor, factor)
            self._current_zoom = new_zoom
            self._notify_calipers_scale_changed()
            self.zoom_changed.emit(self._current_zoom)

    def _notify_calipers_scale_changed(self):
        for item in self._caliper_items:
            item.on_view_scale_changed()

    def wheelEvent(self, event: QWheelEvent):
        """Smooth zooming with mouse wheel centered at mouse position."""
        if self._pixmap_item.pixmap().isNull():
            super().wheelEvent(event)
            return

        delta = event.angleDelta().y()
        if delta > 0:
            self.zoom_in(1.15)
        elif delta < 0:
            self.zoom_out(1 / 1.15)
        event.accept()

    def mousePressEvent(self, event: QMouseEvent):
        # --- 卡尺模式：左键拉卡尺线 / 命中已有卡尺交给图元拖动 ---
        if self._caliper_mode and self._cv_image is not None:
            if event.button() == Qt.MouseButton.LeftButton and not (
                event.modifiers() & Qt.KeyboardModifier.AltModifier
            ):
                image_pos = self._clamp_to_image(self._to_image_pos(event.pos()))
                item = self._caliper_item_at(image_pos)
                if item is not None:
                    super().mousePressEvent(event)
                else:
                    self._draft_caliper_origin = image_pos
                    self._draft_caliper_started = True
                    if self._draft_caliper_line is not None:
                        self._draft_caliper_line.setLine(
                            image_pos.x(),
                            image_pos.y(),
                            image_pos.x(),
                            image_pos.y(),
                        )
                        self._draft_caliper_line.setVisible(True)
                event.accept()
                return

        # --- 手动框选模式：左键用于绘制新选区 / 操作已有选区 ---
        if self._roi_mode and self._cv_image is not None:
            if event.button() == Qt.MouseButton.LeftButton and not (
                event.modifiers() & Qt.KeyboardModifier.AltModifier
            ):
                image_pos = self._to_image_pos(event.pos())
                if self._roi_item_at(image_pos) is not None:
                    # 命中已有选区，交给图元自己处理移动/缩放
                    super().mousePressEvent(event)
                else:
                    self._draft_origin = image_pos
                    self._draft_rect = QRectF(image_pos, image_pos)
                    self._draft_started = True
                    self._update_draft_item()
                event.accept()
                return

        # Middle button or Left button with Alt / Space or simply Middle button pans
        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton and (event.modifiers() & Qt.KeyboardModifier.AltModifier)
        ):
            self._is_panning = True
            self._pan_start_pos = event.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        
        # Also allow Right click drag to pan if user prefers
        if event.button() == Qt.MouseButton.RightButton:
            self._is_panning = True
            self._pan_start_pos = event.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        # 正在拉卡尺线
        if self._draft_caliper_started:
            current = self._clamp_to_image(self._to_image_pos(event.pos()))
            if self._draft_caliper_line is not None:
                self._draft_caliper_line.setLine(
                    self._draft_caliper_origin.x(),
                    self._draft_caliper_origin.y(),
                    current.x(),
                    current.y(),
                )
            event.accept()
            return

        # 正在拉框
        if self._draft_started:
            current = self._to_image_pos(event.pos())
            self._draft_rect = QRectF(self._draft_origin, current).normalized()
            self._update_draft_item()
            event.accept()
            return

        # Handle active panning
        if self._is_panning:
            delta = event.pos() - self._pan_start_pos
            self._pan_start_pos = event.pos()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x()
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y()
            )
            event.accept()
            return

        # Inspect pixel under mouse
        if self._cv_image is not None and not self._pixmap_item.pixmap().isNull():
            scene_pos = self.mapToScene(event.pos())
            item_pos = self._pixmap_item.mapFromScene(scene_pos)
            x, y = int(item_pos.x()), int(item_pos.y())

            pixel_info = get_pixel_info(self._cv_image, x, y)
            if pixel_info is not None:
                self.pixel_hovered.emit(pixel_info)
            else:
                self.pixel_left.emit()
        else:
            self.pixel_left.emit()

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        # 完成卡尺线
        if self._draft_caliper_started:
            self._draft_caliper_started = False
            if self._draft_caliper_line is not None:
                self._draft_caliper_line.setVisible(False)
            end_pos = self._clamp_to_image(self._to_image_pos(event.pos()))
            start_pos = QPointF(self._draft_caliper_origin)
            if QLineF(start_pos, end_pos).length() >= MIN_CALIPER_LENGTH:
                self.add_caliper(start_pos, end_pos)
            event.accept()
            return

        # 完成拉框
        if self._draft_started:
            self._draft_started = False
            rect = QRectF(self._draft_rect) if self._draft_rect is not None else QRectF()
            self._draft_rect = None
            if self._draft_item is not None:
                self._draft_item.setVisible(False)
            if rect.width() >= MIN_ROI_SIZE and rect.height() >= MIN_ROI_SIZE:
                self.add_roi(rect)
            event.accept()
            return

        if self._is_panning:
            self._is_panning = False
            self.setCursor(Qt.CursorShape.CrossCursor)
            event.accept()
            return

        super().mouseReleaseEvent(event)

    def leaveEvent(self, event):
        self.pixel_left.emit()
        super().leaveEvent(event)

    # ------------------------------------------------------------------
    # Manual ROI selection
    # ------------------------------------------------------------------
    def _init_draft_item(self):
        item = QGraphicsRectItem()
        pen = QPen(QColor(255, 190, 0), 1.4)
        pen.setCosmetic(True)
        pen.setStyle(Qt.PenStyle.DashLine)
        item.setPen(pen)
        item.setBrush(QBrush(QColor(255, 190, 0, 40)))
        item.setZValue(25)
        item.setVisible(False)
        self._scene.addItem(item)
        self._draft_item = item

    def _update_draft_item(self):
        if self._draft_item is None or self._draft_rect is None:
            return
        self._draft_item.setRect(self._draft_rect)
        self._draft_item.setVisible(True)

    def _to_image_pos(self, view_pos) -> QPointF:
        """Map a viewport position to image pixel coordinates."""
        scene_pos = self.mapToScene(view_pos)
        return self._pixmap_item.mapFromScene(scene_pos)

    def _roi_item_at(self, image_pos: QPointF):
        for item in reversed(self._roi_items):
            if item.contains(image_pos):
                return item
        return None

    def is_roi_mode(self) -> bool:
        return self._roi_mode

    def set_roi_mode(self, enabled: bool):
        """Enable/disable the left-drag manual ROI selection mode."""
        enabled = bool(enabled)
        if enabled == self._roi_mode:
            return
        if enabled and self._caliper_mode:
            self.set_caliper_mode(False)
        self._roi_mode = enabled
        if not enabled:
            self._draft_started = False
            self._draft_rect = None
            if self._draft_item is not None:
                self._draft_item.setVisible(False)
        self.roi_mode_changed.emit(enabled)

    def _clamp_to_image(self, point: QPointF) -> QPointF:
        """将点限制在图像像素范围内。"""
        if self._cv_image is None:
            return QPointF(point)
        height, width = self._cv_image.shape[:2]
        x = min(max(point.x(), 0.0), max(width - 1.0, 0.0))
        y = min(max(point.y(), 0.0), max(height - 1.0, 0.0))
        return QPointF(x, y)

    # ------------------------------------------------------------------
    # 卡尺（Caliper）
    # ------------------------------------------------------------------
    def _init_caliper_draft_item(self):
        item = QGraphicsLineItem()
        pen = QPen(QColor(255, 190, 0), 1.5)
        pen.setCosmetic(True)
        pen.setStyle(Qt.PenStyle.DashLine)
        item.setPen(pen)
        item.setZValue(25)
        item.setVisible(False)
        self._scene.addItem(item)
        self._draft_caliper_line = item

    def is_caliper_mode(self) -> bool:
        return self._caliper_mode

    def set_caliper_mode(self, enabled: bool):
        enabled = bool(enabled)
        if enabled == self._caliper_mode:
            return
        if enabled and self._roi_mode:
            self._roi_mode = False
            self._draft_started = False
            self._draft_rect = None
            if self._draft_item is not None:
                self._draft_item.setVisible(False)
            self.roi_mode_changed.emit(False)
        self._caliper_mode = enabled
        if not enabled:
            self._draft_caliper_started = False
            if self._draft_caliper_line is not None:
                self._draft_caliper_line.setVisible(False)
        self.caliper_mode_changed.emit(enabled)

    @staticmethod
    def _as_pointf(point) -> QPointF:
        if isinstance(point, QPointF):
            return QPointF(point)
        return QPointF(float(point[0]), float(point[1]))

    def add_caliper(self, start, end, params=None):
        """在图像坐标中添加一个卡尺线段，返回 CaliperItem 或 None。"""
        if self._cv_image is None:
            return None
        start_pt = self._clamp_to_image(self._as_pointf(start))
        end_pt = self._clamp_to_image(self._as_pointf(end))
        if QLineF(start_pt, end_pt).length() < MIN_CALIPER_LENGTH:
            return None
        if params is None and callable(self.caliper_params_factory):
            params = self.caliper_params_factory()
        height, width = self._cv_image.shape[:2]
        bounds = QRectF(0.0, 0.0, float(max(width - 1, 0)), float(max(height - 1, 0)))
        item = CaliperItem(start_pt, end_pt, params=params, bounds=bounds)
        item.changed.connect(self._on_caliper_geometry_changed)
        item.request_delete.connect(self.remove_caliper_item)
        self._scene.addItem(item)
        self._caliper_items.append(item)
        self._renumber_calipers()
        self._scene.clearSelection()
        item.setSelected(True)
        self.caliper_changed.emit()
        return item

    def _on_caliper_geometry_changed(self, item=None):
        if item is not None:
            self.caliper_item_changed.emit(item)
        else:
            self.caliper_changed.emit()

    def remove_caliper_item(self, item):
        if item in self._caliper_items:
            self._caliper_items.remove(item)
            if item.scene() is not None:
                self._scene.removeItem(item)
            self._renumber_calipers()
            self.caliper_changed.emit()

    def clear_calipers(self):
        if not self._caliper_items:
            return
        for item in list(self._caliper_items):
            if item.scene() is not None:
                self._scene.removeItem(item)
        self._caliper_items = []
        self.caliper_changed.emit()

    def _renumber_calipers(self):
        for index, item in enumerate(self._caliper_items):
            item.set_label(f"C{index + 1}")

    def get_caliper_items(self) -> list:
        return list(self._caliper_items)

    def caliper_count(self) -> int:
        return len(self._caliper_items)

    def _caliper_item_at(self, image_pos: QPointF):
        for item in reversed(self._caliper_items):
            if item.hit_test(image_pos):
                return item
        return None

    def _on_scene_selection_changed(self):
        for item in self._caliper_items:
            item.update()
        selected = next(
            (item for item in self._caliper_items if item.isSelected()), None
        )
        self.caliper_selection_changed.emit(selected)

    def add_roi(self, rect: QRectF):
        """Add an ROI box in image coordinates. Returns the new item or None."""
        if self._cv_image is None:
            return None
        height, width = self._cv_image.shape[:2]
        bounds = QRectF(0, 0, width, height)
        clipped = QRectF(rect).normalized().intersected(bounds)
        if clipped.width() < MIN_ROI_SIZE or clipped.height() < MIN_ROI_SIZE:
            return None

        item = QRRoiItem(clipped, label="", bounds=bounds)
        item.changed.connect(self.roi_changed.emit)
        item.request_decode.connect(self.roi_decode_requested.emit)
        item.request_delete.connect(self.remove_roi_item)
        self._scene.addItem(item)
        self._roi_items.append(item)
        self._renumber_rois()
        self.roi_changed.emit()
        return item

    def remove_roi_item(self, item):
        if item in self._roi_items:
            self._roi_items.remove(item)
            if item.scene() is not None:
                self._scene.removeItem(item)
            self._renumber_rois()
            self.roi_changed.emit()

    def clear_rois(self):
        if not self._roi_items:
            return
        for item in list(self._roi_items):
            if item.scene() is not None:
                self._scene.removeItem(item)
        self._roi_items = []
        self.roi_changed.emit()

    def _renumber_rois(self):
        for index, item in enumerate(self._roi_items):
            item.set_label(f"ROI {index + 1}")

    def get_roi_rects(self):
        """Return current ROI boxes as a list of (x, y, w, h) in image pixels."""
        result = []
        for item in self._roi_items:
            rect = item.rect()
            result.append(
                (
                    int(round(rect.x())),
                    int(round(rect.y())),
                    int(round(rect.width())),
                    int(round(rect.height())),
                )
            )
        return result

    def roi_count(self) -> int:
        return len(self._roi_items)

    # ------------------------------------------------------------------
    # Decode result overlay
    # ------------------------------------------------------------------
    def clear_results(self):
        for item in self._result_items:
            if item.scene() is not None:
                self._scene.removeItem(item)
        self._result_items = []

    def show_results(self, results):
        """Draw decoded symbols as an overlay (never modifies pixel data)."""
        self.clear_results()
        if not results:
            return

        color = QColor(0, 210, 130)
        for index, res in enumerate(results):
            points = [QPointF(p[0], p[1]) for p in res.points]
            if len(points) >= 3:
                polygon_item = QGraphicsPolygonItem(QPolygonF(points))
                pen = QPen(color, 2.0)
                pen.setCosmetic(True)
                polygon_item.setPen(pen)
                fill = QColor(color)
                fill.setAlpha(45)
                polygon_item.setBrush(QBrush(fill))
                polygon_item.setZValue(30)
                self._scene.addItem(polygon_item)
                self._result_items.append(polygon_item)
                anchor = QPointF(points[0].x(), points[0].y())
            else:
                bx, by, bw, bh = res.bbox
                rect_item = QGraphicsRectItem(QRectF(bx, by, bw, bh))
                pen = QPen(color, 2.0)
                pen.setCosmetic(True)
                rect_item.setPen(pen)
                rect_item.setZValue(30)
                self._scene.addItem(rect_item)
                self._result_items.append(rect_item)
                anchor = QPointF(bx, by)

            text_item = QGraphicsSimpleTextItem(self._short_text(index, res.text))
            text_item.setFlag(
                QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True
            )
            text_item.setBrush(QBrush(color))
            text_item.setPos(anchor)
            text_item.setZValue(31)
            self._scene.addItem(text_item)
            self._result_items.append(text_item)

    @staticmethod
    def _short_text(index: int, text: str) -> str:
        preview = text if len(text) <= 28 else text[:28] + "…"
        return f"{index + 1}. {preview}"

    def focus_on_rect(self, rect: QRectF):
        """Center the view on a decoded symbol so the user can inspect it."""
        if rect is None or rect.isEmpty():
            return
        if self._current_zoom < 0.6:
            self.reset_zoom()
        self.centerOn(rect.center())

    # ------------------------------------------------------------------
    # Keyboard
    # ------------------------------------------------------------------
    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self._caliper_mode:
            self.set_caliper_mode(False)
            event.accept()
            return

        if event.key() == Qt.Key.Key_Escape and self._roi_mode:
            self.set_roi_mode(False)
            event.accept()
            return

        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            removed = False
            for item in list(self._roi_items):
                if item.isSelected():
                    self.remove_roi_item(item)
                    removed = True
            if removed:
                event.accept()
                return
            removed = False
            for item in list(self._caliper_items):
                if item.isSelected():
                    self.remove_caliper_item(item)
                    removed = True
            if removed:
                event.accept()
                return

        super().keyPressEvent(event)
