"""
Main Window for the OpenCV Image Processing and Inspection Tool.
Assembles Canvas, Pixel Inspector, Control Panel, Menu, Toolbar, and Status Bar.
"""

from pathlib import Path
from typing import Optional
import logging
import re
import cv2
import numpy as np
from PyQt6.QtCore import Qt, QRectF, QTimer
from PyQt6.QtGui import QAction, QIcon, QKeySequence, QDragEnterEvent, QDropEvent
from PyQt6.QtWidgets import (
    QMainWindow,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QSplitter,
    QFileDialog,
    QMessageBox,
    QLabel,
    QToolBar,
    QStatusBar,
    QApplication,
)

try:
    from core.history_manager import HistoryManager
    from core.qr_decoder import QRDecoder, ZXING_AVAILABLE
    from core.caliper import CaliperParams, detect_caliper_edges
    from utils.io_utils import read_image, save_image
except (ImportError, ValueError):
    from ..core.history_manager import HistoryManager
    from ..core.qr_decoder import QRDecoder, ZXING_AVAILABLE
    from ..core.caliper import CaliperParams, detect_caliper_edges
    from ..utils.io_utils import read_image, save_image
from .canvas import ImageCanvas
from .pixel_hud import PixelInspectorWidget
from .control_panel import ControlPanel


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()

        self.setWindowTitle("OpenCV 图像处理与像素检测工具")
        self.resize(1280, 820)
        self.setAcceptDrops(True)

        self.history_mgr = HistoryManager(max_history=25)
        self.current_file_path: Optional[str] = None
        self.qr_decoder = QRDecoder()
        self._qr_results: list = []
        self._active_caliper = None
        self._pending_fit_view: bool = False

        self._init_ui()
        self._create_menus_and_toolbars()
        self._update_ui_state()

    def _init_ui(self):
        # Central Splitter
        main_splitter = QSplitter(Qt.Orientation.Horizontal, self)

        # 1. Left Canvas Area
        self.canvas = ImageCanvas(self)
        self.canvas.pixel_hovered.connect(self._on_pixel_hovered)
        self.canvas.pixel_left.connect(self._on_pixel_left)
        self.canvas.zoom_changed.connect(self._on_zoom_changed)
        main_splitter.addWidget(self.canvas)

        # 2. Right Side Panel
        right_panel = QWidget()
        right_panel.setMinimumWidth(340)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(6, 6, 6, 6)
        right_layout.setSpacing(6)

        # Pixel Inspector
        self.pixel_hud = PixelInspectorWidget(right_panel)
        right_layout.addWidget(self.pixel_hud)

        # Processing Control Panel
        self.control_panel = ControlPanel(right_panel)
        self.control_panel.preview_requested.connect(self._on_preview_requested)
        self.control_panel.apply_requested.connect(self._on_apply_requested)
        self.control_panel.cancel_preview_requested.connect(self._on_cancel_preview)
        self.control_panel.undo_requested.connect(self.action_undo)
        self.control_panel.redo_requested.connect(self.action_redo)
        self.control_panel.reset_requested.connect(self.action_reset)
        self.control_panel.qr_detect_requested.connect(self._on_qr_detect)
        self.control_panel.qr_roi_mode_changed.connect(self._on_qr_roi_mode_from_panel)
        self.control_panel.qr_clear_requested.connect(self._on_qr_clear)
        self.control_panel.qr_locate_requested.connect(self._on_qr_locate)
        self.control_panel.qr_apply_annotation_requested.connect(self._on_qr_apply_annotation)
        self.control_panel.caliper_mode_changed.connect(self._on_caliper_mode_from_panel)
        self.control_panel.caliper_clear_requested.connect(self._on_caliper_clear)
        self.control_panel.caliper_params_changed.connect(self._on_caliper_params_changed)
        self.canvas.roi_decode_requested.connect(self._on_qr_decode_roi_item)
        self.canvas.roi_mode_changed.connect(self._on_qr_roi_mode_from_canvas)
        self.canvas.caliper_mode_changed.connect(self._on_caliper_mode_from_canvas)
        self.canvas.caliper_changed.connect(self._on_caliper_items_changed)
        self.canvas.caliper_item_changed.connect(self._on_caliper_item_geometry_changed)
        self.canvas.caliper_selection_changed.connect(self._on_caliper_selection_changed)
        self.canvas.caliper_params_factory = self._inherited_caliper_params
        right_layout.addWidget(self.control_panel, stretch=1)

        main_splitter.addWidget(right_panel)

        # Set splitter sizes: Canvas takes ~70%, Sidebar takes 380px
        main_splitter.setSizes([900, 380])
        main_splitter.setCollapsible(0, False)
        main_splitter.setCollapsible(1, False)

        self.setCentralWidget(main_splitter)

        # Status Bar
        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)

        self.lbl_status_msg = QLabel("就绪 | 请打开或拖拽一张图像")
        self.lbl_status_size = QLabel("")
        self.lbl_status_zoom = QLabel("缩放: 100%")
        self.lbl_status_hover = QLabel("")

        self.status_bar.addWidget(self.lbl_status_msg, stretch=1)
        self.status_bar.addPermanentWidget(self.lbl_status_hover)
        self.status_bar.addPermanentWidget(self.lbl_status_size)
        self.status_bar.addPermanentWidget(self.lbl_status_zoom)

    def _create_menus_and_toolbars(self):
        menubar = self.menuBar()

        # Toolbar
        toolbar = QToolBar("主工具栏", self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        # File Actions
        file_menu = menubar.addMenu("文件")

        self.act_open = QAction("打开", self)
        self.act_open.setShortcut(QKeySequence.StandardKey.Open)
        self.act_open.setStatusTip("打开本地图像文件")
        self.act_open.triggered.connect(self.open_image_dialog)
        file_menu.addAction(self.act_open)
        toolbar.addAction(self.act_open)

        self.act_save = QAction("保存", self)
        self.act_save.setShortcut(QKeySequence.StandardKey.Save)
        self.act_save.setStatusTip("覆盖保存当前图像")
        self.act_save.triggered.connect(self.save_image_current)
        file_menu.addAction(self.act_save)
        toolbar.addAction(self.act_save)

        self.act_save_as = QAction("另存为...", self)
        self.act_save_as.setShortcut(QKeySequence.StandardKey.SaveAs)
        self.act_save_as.setStatusTip("另存图像到新文件")
        self.act_save_as.triggered.connect(self.save_image_as_dialog)
        file_menu.addAction(self.act_save_as)

        file_menu.addSeparator()

        self.act_exit = QAction("退出", self)
        self.act_exit.setShortcut(QKeySequence.StandardKey.Quit)
        self.act_exit.triggered.connect(self.close)
        file_menu.addAction(self.act_exit)

        toolbar.addSeparator()

        # Edit Actions
        edit_menu = menubar.addMenu("编辑")

        self.act_undo = QAction("撤销", self)
        self.act_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.act_undo.setStatusTip("撤销上一步操作")
        self.act_undo.triggered.connect(self.action_undo)
        edit_menu.addAction(self.act_undo)
        toolbar.addAction(self.act_undo)

        self.act_redo = QAction("重做", self)
        self.act_redo.setShortcut(QKeySequence.StandardKey.Redo)
        self.act_redo.setStatusTip("恢复重做上一步撤销的操作")
        self.act_redo.triggered.connect(self.action_redo)
        edit_menu.addAction(self.act_redo)
        toolbar.addAction(self.act_redo)

        self.act_reset = QAction("恢复原图", self)
        self.act_reset.setShortcut("Ctrl+Shift+R")
        self.act_reset.setStatusTip("放弃所有修改并恢复到打开时的原图")
        self.act_reset.triggered.connect(self.action_reset)
        edit_menu.addAction(self.act_reset)
        toolbar.addAction(self.act_reset)

        toolbar.addSeparator()

        # View Actions
        view_menu = menubar.addMenu("视图")

        self.act_fit = QAction("适应窗口", self)
        self.act_fit.setShortcut("Ctrl+0")
        self.act_fit.setStatusTip("自适应窗口完整显示图像")
        self.act_fit.triggered.connect(self.canvas.fit_to_window)
        view_menu.addAction(self.act_fit)
        toolbar.addAction(self.act_fit)

        self.act_actual = QAction("1:1 像素", self)
        self.act_actual.setShortcut("Ctrl+1")
        self.act_actual.setStatusTip("以 1:1 原始尺寸缩放显示")
        self.act_actual.triggered.connect(self.canvas.reset_zoom)
        view_menu.addAction(self.act_actual)
        toolbar.addAction(self.act_actual)

        self.act_zoom_in = QAction("放大", self)
        self.act_zoom_in.setShortcut(QKeySequence.StandardKey.ZoomIn)
        self.act_zoom_in.triggered.connect(lambda: self.canvas.zoom_in(1.25))
        view_menu.addAction(self.act_zoom_in)

        self.act_zoom_out = QAction("缩小", self)
        self.act_zoom_out.setShortcut(QKeySequence.StandardKey.ZoomOut)
        self.act_zoom_out.triggered.connect(lambda: self.canvas.zoom_out(0.8))
        view_menu.addAction(self.act_zoom_out)

        toolbar.addSeparator()

        # Tool Actions
        tool_menu = menubar.addMenu("工具")

        self.act_caliper = QAction("卡尺测量", self)
        self.act_caliper.setShortcut("F7")
        self.act_caliper.setCheckable(True)
        self.act_caliper.setStatusTip(
            "左键拖拽画带方向的卡尺线段，沿搜索方向按阈值检测边缘（Esc 退出，Del 删除）"
        )
        self.act_caliper.toggled.connect(self._on_caliper_mode_from_action)
        tool_menu.addAction(self.act_caliper)
        toolbar.addAction(self.act_caliper)

        self.act_caliper_clear = QAction("清除全部卡尺", self)
        self.act_caliper_clear.setStatusTip("清除画布上所有卡尺与检测结果")
        self.act_caliper_clear.triggered.connect(self._on_caliper_clear)
        tool_menu.addAction(self.act_caliper_clear)
        tool_menu.addSeparator()

        self.act_qr_detect = QAction("识别二维码", self)
        self.act_qr_detect.setShortcut("F5")
        self.act_qr_detect.setStatusTip("识别当前图像中的二维码（有选区时优先识别框内）")
        self.act_qr_detect.triggered.connect(self._on_qr_detect_action)
        tool_menu.addAction(self.act_qr_detect)
        toolbar.addAction(self.act_qr_detect)

        self.act_qr_roi = QAction("框选二维码", self)
        self.act_qr_roi.setShortcut("F6")
        self.act_qr_roi.setCheckable(True)
        self.act_qr_roi.setStatusTip("左键拖拽画出识别区域，双击选区立即识别，Del 删除")
        self.act_qr_roi.toggled.connect(self._on_qr_roi_mode_from_action)
        tool_menu.addAction(self.act_qr_roi)
        toolbar.addAction(self.act_qr_roi)

        self.act_qr_clear = QAction("清除选框与标注", self)
        self.act_qr_clear.setStatusTip("清除所有手动选区与识别标注")
        self.act_qr_clear.triggered.connect(self._on_qr_clear)
        tool_menu.addAction(self.act_qr_clear)

        # Help Actions
        help_menu = menubar.addMenu("帮助")

        act_shortcuts = QAction("使用提示与快捷键", self)
        act_shortcuts.triggered.connect(self._show_shortcuts_dialog)
        help_menu.addAction(act_shortcuts)

        act_about = QAction("关于", self)
        act_about.triggered.connect(self._show_about_dialog)
        help_menu.addAction(act_about)

    def showEvent(self, event):
        super().showEvent(event)
        if self._pending_fit_view:
            self._pending_fit_view = False
            QTimer.singleShot(0, self.canvas.fit_to_window)

    def load_image_from_path(self, path_str: str) -> bool:
        """Load and display an image from file path."""
        img = read_image(path_str)
        if img is None:
            QMessageBox.warning(self, "读取失败", f"无法加载图像文件：\n{path_str}")
            return False

        self.current_file_path = path_str
        self.history_mgr.set_initial_image(img)
        if self.isVisible():
            self.canvas.set_image(img, fit_view=True)
            self._pending_fit_view = False
        else:
            # 窗口尚未完成首次布局时延后至 showEvent 执行自适应缩放，避免视口未就绪缩成极小图
            self.canvas.set_image(img, fit_view=False)
            self._pending_fit_view = True
        self.control_panel.set_base_image(img)

        filename = Path(path_str).name
        self.setWindowTitle(f"OpenCV 图像处理与像素检测工具 - [{filename}]")

        h, w = img.shape[:2]
        channels = 1 if len(img.shape) == 2 else img.shape[2]
        c_str = "灰度图" if channels == 1 else "BGR彩色"
        self.lbl_status_size.setText(f"尺寸: {w} × {h} | {c_str}")
        self.lbl_status_msg.setText(f"已加载: {filename}")

        # 新图载入：清空上一张图的选区与识别结果
        self.canvas.clear_rois()
        self.canvas.clear_results()
        self._qr_results = []
        self.control_panel.set_qr_results([])
        self.control_panel.set_qr_diagnostics({}, [], 0.0)
        self.control_panel.set_qr_status("未识别")
        self.control_panel.set_qr_source_file(path_str)

        # 新图载入：清空全部卡尺
        self._active_caliper = None
        self.canvas.clear_calipers()
        self.control_panel.set_caliper_selection(None, None, None)

        self._update_ui_state()
        return True

    def open_image_dialog(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图像文件",
            "",
            "图像文件 (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff);;所有文件 (*.*)",
        )
        if file_path:
            self.load_image_from_path(file_path)

    def save_image_current(self):
        if self.history_mgr.current_image is None:
            return
        if self.current_file_path:
            success = save_image(self.current_file_path, self.history_mgr.current_image)
            if success:
                self.lbl_status_msg.setText(f"已保存当前更改到: {self.current_file_path}")
            else:
                QMessageBox.critical(self, "保存失败", "无法保存文件，请检查写入权限或路径。")
        else:
            self.save_image_as_dialog()

    def save_image_as_dialog(self):
        if self.history_mgr.current_image is None:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "另存为图像",
            "processed_image.png",
            "PNG 图像 (*.png);;JPEG 图像 (*.jpg *.jpeg);;BMP 图像 (*.bmp);;所有文件 (*.*)",
        )
        if file_path:
            success = save_image(file_path, self.history_mgr.current_image)
            if success:
                self.current_file_path = file_path
                filename = Path(file_path).name
                self.setWindowTitle(f"OpenCV 图像处理与像素检测工具 - [{filename}]")
                self.lbl_status_msg.setText(f"已另存到: {file_path}")
            else:
                QMessageBox.critical(self, "保存失败", "无法保存文件，请检查写入权限或路径。")

    def action_undo(self):
        prev = self.history_mgr.undo()
        if prev is not None:
            self.canvas.set_image(prev, fit_view=False)
            self.control_panel.set_base_image(prev)
            self._refresh_calipers_after_image_change()
            self.lbl_status_msg.setText(f"已撤销: {self.history_mgr.current_description}")
            self._update_ui_state()

    def action_redo(self):
        nxt = self.history_mgr.redo()
        if nxt is not None:
            self.canvas.set_image(nxt, fit_view=False)
            self.control_panel.set_base_image(nxt)
            self._refresh_calipers_after_image_change()
            self.lbl_status_msg.setText(f"已重做: {self.history_mgr.current_description}")
            self._update_ui_state()

    def action_reset(self):
        orig = self.history_mgr.reset_to_original()
        if orig is not None:
            self.canvas.set_image(orig, fit_view=False)
            self.control_panel.set_base_image(orig)
            self._refresh_calipers_after_image_change()
            self.lbl_status_msg.setText("已恢复为初始原图")
            self._update_ui_state()

    def _on_preview_requested(self, preview_img: np.ndarray):
        """Show preview without modifying history stack."""
        self.canvas.set_image(preview_img, fit_view=False)
        self._refresh_calipers_after_image_change()

    def _on_cancel_preview(self):
        """Restore canvas to current committed image."""
        current = self.history_mgr.current_image
        if current is not None:
            self.canvas.set_image(current, fit_view=False)
            self._refresh_calipers_after_image_change()

    def _on_apply_requested(self, committed_img: np.ndarray, desc: str):
        """Commit an operation to history stack."""
        self.history_mgr.push_state(committed_img, desc)
        self.canvas.set_image(committed_img, fit_view=False)
        self.control_panel.set_base_image(committed_img)
        self._refresh_calipers_after_image_change()
        self.lbl_status_msg.setText(f"已应用: {desc}")
        self._update_ui_state()

    def _on_pixel_hovered(self, pixel_info: dict):
        cur_img = self.canvas.get_cv_image()
        self.pixel_hud.update_pixel(pixel_info, cur_img)
        
        # Update status bar hover text
        x, y = pixel_info["x"], pixel_info["y"]
        gray = pixel_info["gray"]
        r, g, b = pixel_info["rgb"]
        if pixel_info["is_gray"]:
            self.lbl_status_hover.setText(f"(X:{x}, Y:{y}) | 灰度:{gray}")
        else:
            self.lbl_status_hover.setText(
                f"(X:{x}, Y:{y}) | 灰度:{gray} | RGB:({r},{g},{b})"
            )

    def _on_pixel_left(self):
        self.pixel_hud.clear()
        self.lbl_status_hover.setText("")

    def _on_zoom_changed(self, zoom: float):
        self.lbl_status_zoom.setText(f"缩放: {int(zoom * 100)}%")

    # ------------------------------------------------------------------
    # Caliper (卡尺测量)
    # ------------------------------------------------------------------
    def _inherited_caliper_params(self) -> CaliperParams:
        """新建卡尺继承当前选中卡尺的参数；无选中则用默认值。"""
        active = self._active_caliper
        if active is not None:
            return active.params().copy()
        return CaliperParams()

    def _recompute_caliper(self, item):
        # 用画布当前显示图（含预览中的图像）计算，保证标注与画面一致
        img = self.canvas.get_cv_image()
        if img is None:
            img = self.history_mgr.current_image
        if item is None or img is None:
            if item is not None:
                item.set_result(None)
            return None
        start = item.start()
        end = item.end()
        try:
            result = detect_caliper_edges(
                img, (start.x(), start.y()), (end.x(), end.y()), item.params()
            )
        except Exception as exc:
            logging.getLogger(__name__).exception(
                "卡尺检测计算异常: %s", item.label() or "Caliper"
            )
            self.lbl_status_msg.setText(f"卡尺计算失败: {exc}")
            result = None
        item.set_result(result)
        return result

    def _recompute_all_calipers(self):
        for item in self.canvas.get_caliper_items():
            self._recompute_caliper(item)

    def _refresh_calipers_after_image_change(self):
        items = self.canvas.get_caliper_items()
        if not items:
            return
        self._recompute_all_calipers()
        self._sync_caliper_panel()

    def _sync_caliper_panel(self):
        items = self.canvas.get_caliper_items()
        active = self._active_caliper
        if active not in items:
            active = next((item for item in items if item.isSelected()), None)
        self._active_caliper = active
        if active is None:
            self.control_panel.set_caliper_selection(None, None, None)
        else:
            self.control_panel.set_caliper_selection(
                active, active.params(), active.result(), active.label()
            )

    def _on_caliper_mode_from_action(self, checked: bool):
        if checked:
            self.control_panel.select_tab(ControlPanel.TAB_CALIPER)
        self.canvas.set_caliper_mode(checked)

    def _on_caliper_mode_from_panel(self, checked: bool):
        self.canvas.set_caliper_mode(checked)

    def _on_caliper_mode_from_canvas(self, checked: bool):
        previous = self.act_caliper.blockSignals(True)
        self.act_caliper.setChecked(bool(checked))
        self.act_caliper.blockSignals(previous)
        self.control_panel.sync_caliper_mode_checkbox(bool(checked))
        if checked:
            self.lbl_status_msg.setText(
                "卡尺测量：左键拖拽画线段，拖动端点或线段调整，Del 删除，Esc 退出"
            )
        else:
            self.lbl_status_msg.setText("就绪")

    def _on_caliper_items_changed(self):
        items = self.canvas.get_caliper_items()
        if self._active_caliper not in items:
            self._active_caliper = next(
                (item for item in items if item.isSelected()), None
            )
        # 仅计算尚未生成结果的新增卡尺，避免增删时重复重算全部已有卡尺
        for item in items:
            if item.result() is None:
                self._recompute_caliper(item)
        self._sync_caliper_panel()

    def _on_caliper_item_geometry_changed(self, item):
        """单个卡尺移动或拉伸时，仅重算该卡尺并更新当前面板结果。"""
        if item is None or item not in self.canvas.get_caliper_items():
            return
        self._recompute_caliper(item)
        if item is self._active_caliper:
            self.control_panel.update_caliper_result(item.result(), item.label())

    def _on_caliper_selection_changed(self, item):
        items = self.canvas.get_caliper_items()
        if item not in items:
            item = None
        self._active_caliper = item
        if item is not None and item.result() is None:
            self._recompute_caliper(item)
        self._sync_caliper_panel()

    def _on_caliper_params_changed(self, params):
        active = self._active_caliper
        if active is None or params is None:
            return
        active.set_params(params)
        self._recompute_caliper(active)
        self.control_panel.update_caliper_result(active.result(), active.label())

    def _on_caliper_clear(self):
        self._active_caliper = None
        self.canvas.clear_calipers()
        self.control_panel.set_caliper_selection(None, None, None)
        self.lbl_status_msg.setText("已清除全部卡尺")

    # ------------------------------------------------------------------
    # QR code recognition
    # ------------------------------------------------------------------
    def _sync_qr_roi_ui(self, checked: bool):
        for widget in (self.act_qr_roi, self.control_panel.chk_qr_roi_mode):
            previous = widget.blockSignals(True)
            widget.setChecked(checked)
            widget.blockSignals(previous)

    def _update_qr_mode_status(self, checked: bool):
        if checked:
            self.lbl_status_msg.setText(
                "框选模式：左键拖拽画选区 / 拖动或拖角调整 / 双击选区识别 / Del 删除 / Esc 退出"
            )
        else:
            self.lbl_status_msg.setText("就绪")

    def _on_qr_roi_mode_from_action(self, checked: bool):
        if checked:
            self.control_panel.select_tab(ControlPanel.TAB_QR)
        self._sync_qr_roi_ui(checked)
        self.canvas.set_roi_mode(checked)
        self._update_qr_mode_status(checked)

    def _on_qr_roi_mode_from_panel(self, checked: bool):
        self._sync_qr_roi_ui(checked)
        self.canvas.set_roi_mode(checked)
        self._update_qr_mode_status(checked)

    def _on_qr_roi_mode_from_canvas(self, checked: bool):
        self._sync_qr_roi_ui(checked)
        self._update_qr_mode_status(checked)

    def _on_qr_detect_action(self):
        self.control_panel.select_tab(ControlPanel.TAB_QR)
        self._on_qr_detect(self.control_panel.chk_qr_only_roi.isChecked())

    def _on_qr_detect(self, only_roi: bool = False):
        """Decode QR codes. With ROI boxes present, search inside them first."""
        img = self.canvas.get_cv_image()
        if img is None:
            self.lbl_status_msg.setText("请先打开一张图像")
            return
        if not ZXING_AVAILABLE:
            QMessageBox.warning(
                self,
                "缺少依赖",
                "未安装 zxing-cpp，无法识别二维码。\n\n请执行：\n    pip install zxing-cpp",
            )
            return

        params = self.control_panel.qr_params()
        rects = self.canvas.get_roi_rects() if only_roi else []
        results = []

        if rects:
            for index, rect in enumerate(rects):
                part = self.qr_decoder.decode(img, roi=rect, **params)
                for res in part:
                    res.roi_index = index
                results.extend(part)
            # 口径 B：框内未命中时回退全图，避免选区画小了就漏检
            if not results:
                results = self.qr_decoder.decode(img, roi=None, **params)
        else:
            results = self.qr_decoder.decode(img, roi=None, **params)

        # 多选区重叠或同一码被多个变体命中时去重
        unique = []
        seen = set()
        for res in results:
            key = (res.text, res.bbox)
            if key in seen:
                continue
            seen.add(key)
            unique.append(res)

        source = self.current_file_path or ""
        for res in unique:
            res.source_file = source
        self._apply_qr_extract(unique)

        self._qr_results = unique
        self.canvas.show_results(unique)
        self.control_panel.set_qr_source_file(source)
        self.control_panel.set_qr_results(unique)
        self.control_panel.set_qr_diagnostics(
            self.qr_decoder.last_diagnostics,
            self.qr_decoder.last_variants,
            self.qr_decoder.last_elapsed_ms,
        )

        scope = f"{len(rects)} 个选区" if rects else "整图"
        if unique:
            status = (
                f"识别到 {len(unique)} 个二维码（{scope}，"
                f"{self.qr_decoder.last_elapsed_ms:.1f} ms）"
            )
        else:
            status = f"未识别到二维码（{scope}）\n" + self.qr_decoder.diagnostics_text(
                getattr(img, "shape", None)
            )
        self.control_panel.set_qr_status(status)
        self.lbl_status_msg.setText(status.splitlines()[0])

    def _on_qr_decode_roi_item(self, item):
        """Single ROI double-clicked on the canvas -> decode just that box."""
        img = self.canvas.get_cv_image()
        if img is None or not ZXING_AVAILABLE:
            return

        rect = item.rect()
        roi = (
            int(round(rect.x())),
            int(round(rect.y())),
            int(round(rect.width())),
            int(round(rect.height())),
        )
        roi_index = -1
        try:
            roi_index = self.canvas.get_roi_rects().index(roi)
        except ValueError:
            roi_index = -1

        params = self.control_panel.qr_params()
        results = self.qr_decoder.decode(img, roi=roi, **params)
        source = self.current_file_path or ""
        for res in results:
            res.roi_index = roi_index
            res.source_file = source
        self._apply_qr_extract(results)

        self._qr_results = results
        self.canvas.show_results(results)
        self.control_panel.set_qr_results(results)
        self.control_panel.set_qr_source_file(source)
        self.control_panel.set_qr_diagnostics(
            self.qr_decoder.last_diagnostics,
            self.qr_decoder.last_variants,
            self.qr_decoder.last_elapsed_ms,
        )

        label = f"ROI {roi_index + 1}" if roi_index >= 0 else "选区"
        if results:
            status = f"{label} 识别到 {len(results)} 个二维码（{self.qr_decoder.last_elapsed_ms:.1f} ms）"
        else:
            status = f"{label} 未识别到二维码\n" + self.qr_decoder.diagnostics_text(
                getattr(img, "shape", None)
            )
        self.control_panel.set_qr_status(status)
        self.lbl_status_msg.setText(status.splitlines()[0])

    def _on_qr_clear(self):
        self.canvas.clear_rois()
        self.canvas.clear_results()
        self._qr_results = []
        self.control_panel.set_qr_results([])
        self.control_panel.set_qr_diagnostics({}, [], 0.0)
        self.control_panel.set_qr_status("已清除选框与标注")
        self.lbl_status_msg.setText("已清除选框与标注")

    def _on_qr_locate(self, index: int):
        if not (0 <= index < len(self._qr_results)):
            return
        bx, by, bw, bh = self._qr_results[index].bbox
        self.canvas.focus_on_rect(QRectF(bx, by, bw, bh))
        preview = self._qr_results[index].text
        if len(preview) > 40:
            preview = preview[:40] + "…"
        self.lbl_status_msg.setText(f"已定位第 {index + 1} 个二维码：{preview}")

    def _apply_qr_extract(self, results):
        """Apply the optional user regex to every result's text."""
        pattern = self.control_panel.qr_extract_regex()
        if not pattern:
            return
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            self.control_panel.set_qr_status(f"提取正则无效：{exc}")
            return
        for res in results:
            match = regex.search(res.text)
            if match is None:
                continue
            res.extracted = match.group(1) if match.groups() else match.group(0)

    def _on_qr_apply_annotation(self):
        """Burn boxes + text into pixels, pushed to history so Ctrl+Z undoes it."""
        img = self.canvas.get_cv_image()
        if img is None or not self._qr_results:
            self.lbl_status_msg.setText("没有可标注的识别结果")
            return
        annotated = self._draw_qr_annotations(img, self._qr_results)
        desc = f"二维码标注 ({len(self._qr_results)} 个)"
        self.canvas.clear_results()  # 避免 overlay 与烧录的文字重叠
        self._on_apply_requested(annotated, desc)
        self.control_panel.set_qr_status(f"{desc} 已应用，可 Ctrl+Z 撤销")

    @staticmethod
    def _draw_qr_annotations(img: np.ndarray, results) -> np.ndarray:
        """Draw boxes and labels into a copy of the image."""
        canvas = img.copy()
        if canvas.ndim == 2:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

        color = (130, 210, 0)  # BGR
        for index, res in enumerate(results):
            points = res.points
            if len(points) >= 3:
                polygon = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [polygon], True, color, 2)
                anchor_x, anchor_y = points[0][0], points[0][1]
            else:
                bx, by, bw, bh = res.bbox
                cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), color, 2)
                anchor_x, anchor_y = bx, by

            label = res.extracted or res.text
            label = f"{index + 1}. {label}"
            if len(label) > 48:
                label = label[:48] + "..."
            # cv2.putText 仅支持 ASCII，非 ASCII 字符会显示为 '?'
            cv2.putText(
                canvas,
                label,
                (int(anchor_x), max(14, int(anchor_y) - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                1,
                cv2.LINE_AA,
            )
        return canvas

    def _update_ui_state(self):
        has_img = self.history_mgr.current_image is not None
        can_undo = self.history_mgr.can_undo()
        can_redo = self.history_mgr.can_redo()
        can_reset = has_img and (self.history_mgr.original_image is not None)

        self.act_save.setEnabled(has_img)
        self.act_save_as.setEnabled(has_img)
        self.act_undo.setEnabled(can_undo)
        self.act_redo.setEnabled(can_redo)
        self.act_reset.setEnabled(can_reset)
        self.act_fit.setEnabled(has_img)
        self.act_actual.setEnabled(has_img)
        self.act_zoom_in.setEnabled(has_img)
        self.act_zoom_out.setEnabled(has_img)

        self.act_caliper.setEnabled(has_img)
        self.act_caliper_clear.setEnabled(has_img)
        self.control_panel.set_caliper_enabled(has_img)
        if not has_img:
            if self.canvas.is_caliper_mode():
                self.canvas.set_caliper_mode(False)
            self._active_caliper = None

        self.act_qr_detect.setEnabled(has_img)
        self.act_qr_roi.setEnabled(has_img)
        self.act_qr_clear.setEnabled(has_img)
        self.control_panel.set_qr_enabled(has_img)

        self.control_panel.update_history_state(can_undo, can_redo, can_reset)

    # Drag and Drop support
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if urls:
            file_path = urls[0].toLocalFile()
            if file_path:
                self.load_image_from_path(file_path)

    def _show_shortcuts_dialog(self):
        msg = (
            "<b>鼠标与视口交互：</b><br>"
            "• <b>滚轮缩放</b>：以鼠标所在位置为中心平滑放大/缩小<br>"
            "• <b>鼠标平移</b>：按住鼠标中键或右键拖拽画布<br>"
            "• <b>鼠标取色</b>：鼠标在图像上移动即可在右侧和状态栏实时查看坐标、灰度 Gray 与 RGB<br><br>"
            "<b>常用快捷键：</b><br>"
            "• <b>Ctrl + O</b>: 打开图像<br>"
            "• <b>Ctrl + S</b>: 保存图像<br>"
            "• <b>Ctrl + Z</b>: 撤销上一步<br>"
            "• <b>Ctrl + Y</b>: 重做<br>"
            "• <b>Ctrl + 0</b>: 适应窗口缩放<br>"
            "• <b>Ctrl + 1</b>: 1:1 原始尺寸<br>"
            "• <b>Ctrl + + / -</b>: 放大 / 缩小<br><br>"
            "<b>卡尺测量（每卡尺参数独立）：</b><br>"
            "• <b>F7</b>: 开启/关闭卡尺绘制模式<br>"
            "• 卡尺模式下 <b>左键拖拽</b> 画带方向的线段（起点→终点为搜索方向）<br>"
            "• 拖动两端手柄调整长度/方向，拖动线段整体移动，<b>Del</b> 删除选中卡尺，<b>Esc</b> 退出模式<br>"
            "• 在“卡尺测量”页调整当前卡尺：首边/最强边/所有边、亮到暗/暗到亮、梯度阈值、平滑窗口<br><br>"
            "<b>二维码识别：</b><br>"
            "• <b>F5</b>: 识别当前图像（有选区时优先识别框内，未命中回退全图）<br>"
            "• <b>F6</b>: 开启/关闭手动框选模式<br>"
            "• 框选模式下 <b>左键拖拽</b> 画选区，拖动框体或四角可移动/缩放<br>"
            "• <b>双击选区</b> 立即识别该区域，<b>Delete</b> 删除选中选区，<b>Esc</b> 退出框选模式<br>"
            "• 双击结果表任意一行可在画布上定位该码"
        )
        QMessageBox.information(self, "使用提示与快捷键", msg)

    def _show_about_dialog(self):
        msg = (
            "<h3>OpenCV 图像处理与像素检测工具</h3>"
            "<p>基于 Python 3、PyQt6、OpenCV 和 zxing-cpp 构建。</p>"
            "<p>支持实时鼠标取色、灰度值测量、像素放大镜、图像基础变换、阈值二值化、"
            "高斯/均值/中值滤波、Canny/Sobel 边缘检测、1D 卡尺边缘测量（多卡尺/独立阈值/剖面曲线），"
            "以及二维码识别（支持手动框选区域、多码识别、结果导出）。</p>"
        )
        QMessageBox.about(self, "关于", msg)
