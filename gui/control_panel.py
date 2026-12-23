"""
Control panel sidebar containing image processing adjustments and filter controls.
Provides real-time preview and commit/cancel workflows.
"""

from typing import Optional, Callable
import csv
import math
import cv2
import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QCheckBox,
    QComboBox,
    QTabWidget,
    QGroupBox,
    QSpinBox,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QAbstractItemView,
    QFileDialog,
    QApplication,
    QMessageBox,
    QDialog,
    QGridLayout,
    QLineEdit,
    QFrame,
)

try:
    from core.image_processor import ImageProcessor
except (ImportError, ValueError):
    from ..core.image_processor import ImageProcessor

try:
    from utils.io_utils import cv_to_qpixmap
except (ImportError, ValueError):
    from ..utils.io_utils import cv_to_qpixmap

try:
    from core.caliper import (
        CaliperParams,
        MODE_FIRST,
        MODE_STRONGEST,
        MODE_ALL,
        MODE_PAIR,
        PAIR_BRIGHT_BAND,
        PAIR_DARK_BAND,
        POLARITY_BRIGHT_TO_DARK,
        POLARITY_DARK_TO_BRIGHT,
    )
except (ImportError, ValueError):
    from ..core.caliper import (
        CaliperParams,
        MODE_FIRST,
        MODE_STRONGEST,
        MODE_ALL,
        MODE_PAIR,
        PAIR_BRIGHT_BAND,
        PAIR_DARK_BAND,
        POLARITY_BRIGHT_TO_DARK,
        POLARITY_DARK_TO_BRIGHT,
    )

try:
    from .caliper_profile import CaliperProfileWidget
except (ImportError, ValueError):
    from caliper_profile import CaliperProfileWidget


class ControlPanel(QWidget):
    """Sidebar providing image adjustment controls with live preview and apply actions."""

    # Signal when processing preview is generated: (preview_img)
    preview_requested = pyqtSignal(object)
    # Signal when processing is confirmed: (committed_img, description)
    apply_requested = pyqtSignal(object, str)
    # Signal to cancel preview and revert to current base image
    cancel_preview_requested = pyqtSignal()
    # History action signals
    undo_requested = pyqtSignal()
    redo_requested = pyqtSignal()
    reset_requested = pyqtSignal()
    # QR code signals
    qr_detect_requested = pyqtSignal(bool)     # True = only inside ROI boxes
    qr_roi_mode_changed = pyqtSignal(bool)
    qr_clear_requested = pyqtSignal()
    qr_locate_requested = pyqtSignal(int)      # row index of the result to focus
    qr_apply_annotation_requested = pyqtSignal()  # burn boxes+text into the image
    # Caliper signals
    caliper_mode_changed = pyqtSignal(bool)
    caliper_clear_requested = pyqtSignal()
    caliper_params_changed = pyqtSignal(object)  # CaliperParams of selected caliper

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._base_image: Optional[np.ndarray] = None
        self._current_preview_img: Optional[np.ndarray] = None
        self._is_previewing: bool = False

        self._qr_results: list = []
        self._qr_diagnostics: dict = {}
        self._qr_variants: list = []
        self._qr_elapsed_ms: float = 0.0
        self._qr_source_file: str = ""

        self._caliper_active: object = None
        self._caliper_params_loading: bool = False

        self._init_ui()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(6)

        # Tab Widget for organized categories
        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(self._on_tab_changed)

        self.tab_basic = self._create_basic_tab()
        self.tab_threshold = self._create_threshold_tab()
        self.tab_filter = self._create_filter_tab()
        self.tab_edge_morph = self._create_edge_morph_tab()
        self.tab_caliper = self._create_caliper_tab()
        self.tab_qr = self._create_qr_tab()

        self.tabs.addTab(self.tab_basic, "基础调整")
        self.tabs.addTab(self.tab_threshold, "阈值分割")
        self.tabs.addTab(self.tab_filter, "滤波平滑")
        self.tabs.addTab(self.tab_edge_morph, "边缘形态")
        self.tabs.addTab(self.tab_caliper, "卡尺测量")
        self.tabs.addTab(self.tab_qr, "二维码")

        main_layout.addWidget(self.tabs, stretch=1)

        # Bottom History Bar (Undo, Redo, Reset)
        history_group = QGroupBox("📜 操作历史")
        h_layout = QHBoxLayout(history_group)
        h_layout.setContentsMargins(6, 6, 6, 6)

        self.btn_undo = QPushButton("↩ 撤销")
        self.btn_undo.clicked.connect(self.undo_requested.emit)
        self.btn_undo.setEnabled(False)

        self.btn_redo = QPushButton("↪ 重做")
        self.btn_redo.clicked.connect(self.redo_requested.emit)
        self.btn_redo.setEnabled(False)

        self.btn_reset = QPushButton("↺ 恢复原图")
        self.btn_reset.clicked.connect(self.reset_requested.emit)
        self.btn_reset.setEnabled(False)

        h_layout.addWidget(self.btn_undo)
        h_layout.addWidget(self.btn_redo)
        h_layout.addWidget(self.btn_reset)
        main_layout.addWidget(history_group)

    def set_base_image(self, img: Optional[np.ndarray]):
        """Sets the working image that operations apply onto."""
        self._base_image = img
        self._current_preview_img = None
        self._is_previewing = False
        self._reset_all_sliders_silent()

    def update_history_state(self, can_undo: bool, can_redo: bool, can_reset: bool):
        self.btn_undo.setEnabled(can_undo)
        self.btn_redo.setEnabled(can_redo)
        self.btn_reset.setEnabled(can_reset)

    # -------------------------------------------------------------
    # 1. Basic Adjustments Tab
    # -------------------------------------------------------------
    def _create_basic_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Grayscale & Invert quick buttons
        btn_layout = QHBoxLayout()
        self.btn_grayscale = QPushButton("灰度化 (Gray)")
        self.btn_grayscale.clicked.connect(self._on_apply_grayscale)

        self.btn_invert = QPushButton("颜色反转 (Invert)")
        self.btn_invert.clicked.connect(self._on_apply_invert)

        btn_layout.addWidget(self.btn_grayscale)
        btn_layout.addWidget(self.btn_invert)
        layout.addLayout(btn_layout)

        # Brightness Slider
        layout.addWidget(QLabel("亮度调节 (Brightness):"))
        self.slider_brightness = QSlider(Qt.Orientation.Horizontal)
        self.slider_brightness.setRange(-100, 100)
        self.slider_brightness.setValue(0)
        self.lbl_brightness_val = QLabel("0")
        b_box = QHBoxLayout()
        b_box.addWidget(self.slider_brightness)
        b_box.addWidget(self.lbl_brightness_val)
        layout.addLayout(b_box)
        self.slider_brightness.valueChanged.connect(self._on_bc_slider_changed)

        # Contrast Slider
        layout.addWidget(QLabel("对比度调节 (Contrast):"))
        self.slider_contrast = QSlider(Qt.Orientation.Horizontal)
        self.slider_contrast.setRange(-100, 100)
        self.slider_contrast.setValue(0)
        self.lbl_contrast_val = QLabel("0")
        c_box = QHBoxLayout()
        c_box.addWidget(self.slider_contrast)
        c_box.addWidget(self.lbl_contrast_val)
        layout.addLayout(c_box)
        self.slider_contrast.valueChanged.connect(self._on_bc_slider_changed)

        # Action buttons for Brightness/Contrast
        bc_btn_layout = QHBoxLayout()
        self.btn_apply_bc = QPushButton("✔ 应用亮度/对比度")
        self.btn_apply_bc.clicked.connect(self._on_apply_brightness_contrast)
        self.btn_reset_bc = QPushButton("✖ 重置调节")
        self.btn_reset_bc.clicked.connect(self._on_reset_brightness_contrast)
        bc_btn_layout.addWidget(self.btn_apply_bc)
        bc_btn_layout.addWidget(self.btn_reset_bc)
        layout.addLayout(bc_btn_layout)

        layout.addStretch()
        return widget

    def _on_apply_grayscale(self):
        if self._base_image is None:
            return
        res = ImageProcessor.to_grayscale(self._base_image)
        self.apply_requested.emit(res, "转换为灰度图")

    def _on_apply_invert(self):
        if self._base_image is None:
            return
        res = ImageProcessor.invert_colors(self._base_image)
        self.apply_requested.emit(res, "色彩反转")

    def _on_bc_slider_changed(self):
        b = self.slider_brightness.value()
        c = self.slider_contrast.value()
        self.lbl_brightness_val.setText(str(b))
        self.lbl_contrast_val.setText(str(c))

        if self._base_image is None:
            return

        if b == 0 and c == 0:
            self.cancel_preview_requested.emit()
            self._current_preview_img = None
            self._is_previewing = False
            return

        self._current_preview_img = ImageProcessor.adjust_brightness_contrast(
            self._base_image, brightness=b, contrast=c
        )
        self._is_previewing = True
        self.preview_requested.emit(self._current_preview_img)

    def _on_apply_brightness_contrast(self):
        if self._current_preview_img is not None:
            b = self.slider_brightness.value()
            c = self.slider_contrast.value()
            self.apply_requested.emit(
                self._current_preview_img, f"调节亮度/对比度 (B:{b}, C:{c})"
            )
            self._reset_brightness_contrast_sliders()

    def _on_reset_brightness_contrast(self):
        self._reset_brightness_contrast_sliders()
        self.cancel_preview_requested.emit()

    def _reset_brightness_contrast_sliders(self):
        self.slider_brightness.blockSignals(True)
        self.slider_contrast.blockSignals(True)
        self.slider_brightness.setValue(0)
        self.slider_contrast.setValue(0)
        self.lbl_brightness_val.setText("0")
        self.lbl_contrast_val.setText("0")
        self.slider_brightness.blockSignals(False)
        self.slider_contrast.blockSignals(False)
        self._current_preview_img = None
        self._is_previewing = False

    # -------------------------------------------------------------
    # 2. Threshold Tab
    # -------------------------------------------------------------
    def _create_threshold_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Mode Selection
        self.cb_thresh_mode = QComboBox()
        self.cb_thresh_mode.addItems(["手动固定阈值 (Binary)", "大津法自适应 (Otsu)"])
        self.cb_thresh_mode.currentIndexChanged.connect(self._on_thresh_params_changed)
        layout.addWidget(QLabel("二值化模式:"))
        layout.addWidget(self.cb_thresh_mode)

        # Threshold slider
        self.lbl_thresh_slider_title = QLabel("阈值 (Threshold: 0-255):")
        layout.addWidget(self.lbl_thresh_slider_title)

        self.slider_thresh = QSlider(Qt.Orientation.Horizontal)
        self.slider_thresh.setRange(0, 255)
        self.slider_thresh.setValue(127)
        self.lbl_thresh_val = QLabel("127")
        t_box = QHBoxLayout()
        t_box.addWidget(self.slider_thresh)
        t_box.addWidget(self.lbl_thresh_val)
        layout.addLayout(t_box)
        self.slider_thresh.valueChanged.connect(self._on_thresh_params_changed)

        # Invert binary checkbox
        self.chk_thresh_inv = QCheckBox("反向二值化 (Inverted Binary)")
        self.chk_thresh_inv.toggled.connect(self._on_thresh_params_changed)
        layout.addWidget(self.chk_thresh_inv)

        # Live preview checkbox
        self.chk_thresh_preview = QCheckBox("实时预览 (Live Preview)")
        self.chk_thresh_preview.setChecked(True)
        self.chk_thresh_preview.toggled.connect(self._on_thresh_params_changed)
        layout.addWidget(self.chk_thresh_preview)

        # Otsu result info label
        self.lbl_otsu_info = QLabel("")
        self.lbl_otsu_info.setStyleSheet("color: #ffca28; font-weight: bold;")
        layout.addWidget(self.lbl_otsu_info)

        # Apply / Cancel buttons
        btn_layout = QHBoxLayout()
        self.btn_apply_thresh = QPushButton("✔ 应用二值化")
        self.btn_apply_thresh.clicked.connect(self._on_apply_threshold)
        self.btn_cancel_thresh = QPushButton("✖ 取消预览")
        self.btn_cancel_thresh.clicked.connect(self._on_cancel_threshold)
        btn_layout.addWidget(self.btn_apply_thresh)
        btn_layout.addWidget(self.btn_cancel_thresh)
        layout.addLayout(btn_layout)

        layout.addStretch()
        return widget

    def _on_thresh_params_changed(self):
        mode_idx = self.cb_thresh_mode.currentIndex()
        thresh_val = self.slider_thresh.value()
        self.lbl_thresh_val.setText(str(thresh_val))
        inverted = self.chk_thresh_inv.isChecked()

        is_otsu = (mode_idx == 1)
        self.slider_thresh.setEnabled(not is_otsu)

        if not self.chk_thresh_preview.isChecked():
            self.cancel_preview_requested.emit()
            return

        if self._base_image is None:
            return

        if is_otsu:
            res, computed = ImageProcessor.threshold_otsu(self._base_image, inverted=inverted)
            self.lbl_otsu_info.setText(f"Otsu 计算阈值: {computed:.1f}")
        else:
            res = ImageProcessor.threshold_binary(self._base_image, thresh_val=thresh_val, inverted=inverted)
            self.lbl_otsu_info.setText("")

        self._current_preview_img = res
        self._is_previewing = True
        self.preview_requested.emit(res)

    def _on_apply_threshold(self):
        if self._current_preview_img is None:
            self._on_thresh_params_changed()

        if self._current_preview_img is not None:
            mode_name = "Otsu" if self.cb_thresh_mode.currentIndex() == 1 else f"阈值={self.slider_thresh.value()}"
            self.apply_requested.emit(self._current_preview_img, f"二值化 ({mode_name})")
            self._current_preview_img = None
            self._is_previewing = False

    def _on_cancel_threshold(self):
        self._current_preview_img = None
        self._is_previewing = False
        self.cancel_preview_requested.emit()

    # -------------------------------------------------------------
    # 3. Filter & Blur Tab
    # -------------------------------------------------------------
    def _create_filter_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        layout.addWidget(QLabel("滤波算法:"))
        self.cb_filter_type = QComboBox()
        self.cb_filter_type.addItems(["高斯滤波 (Gaussian Blur)", "均值滤波 (Mean Blur)", "中值滤波 (Median Blur)"])
        self.cb_filter_type.currentIndexChanged.connect(self._on_filter_params_changed)
        layout.addWidget(self.cb_filter_type)

        # Kernel Size
        layout.addWidget(QLabel("核大小 (Kernel Size: 奇数):"))
        self.slider_ksize = QSlider(Qt.Orientation.Horizontal)
        self.slider_ksize.setRange(1, 15)  # Index for [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 25, 31, 41, 51]
        self.slider_ksize.setValue(2)     # maps to 5
        self.ksize_values = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 25, 31, 41, 51]
        self.lbl_ksize_val = QLabel("5 x 5")
        k_box = QHBoxLayout()
        k_box.addWidget(self.slider_ksize)
        k_box.addWidget(self.lbl_ksize_val)
        layout.addLayout(k_box)
        self.slider_ksize.valueChanged.connect(self._on_filter_params_changed)

        # Sigma for Gaussian
        self.lbl_sigma_title = QLabel("高斯标准差 Sigma (0=自动):")
        layout.addWidget(self.lbl_sigma_title)
        self.slider_sigma = QSlider(Qt.Orientation.Horizontal)
        self.slider_sigma.setRange(0, 100)  # 0.0 to 10.0
        self.slider_sigma.setValue(0)
        self.lbl_sigma_val = QLabel("0.0")
        s_box = QHBoxLayout()
        s_box.addWidget(self.slider_sigma)
        s_box.addWidget(self.lbl_sigma_val)
        layout.addLayout(s_box)
        self.slider_sigma.valueChanged.connect(self._on_filter_params_changed)

        # Live Preview
        self.chk_filter_preview = QCheckBox("实时预览 (Live Preview)")
        self.chk_filter_preview.setChecked(True)
        self.chk_filter_preview.toggled.connect(self._on_filter_params_changed)
        layout.addWidget(self.chk_filter_preview)

        # Apply / Cancel buttons
        btn_layout = QHBoxLayout()
        self.btn_apply_filter = QPushButton("✔ 应用滤波")
        self.btn_apply_filter.clicked.connect(self._on_apply_filter)
        self.btn_cancel_filter = QPushButton("✖ 取消预览")
        self.btn_cancel_filter.clicked.connect(self._on_cancel_filter)
        btn_layout.addWidget(self.btn_apply_filter)
        btn_layout.addWidget(self.btn_cancel_filter)
        layout.addLayout(btn_layout)

        layout.addStretch()
        return widget

    def _get_current_ksize(self) -> int:
        idx = min(self.slider_ksize.value(), len(self.ksize_values) - 1)
        return self.ksize_values[idx]

    def _on_filter_params_changed(self):
        ksize = self._get_current_ksize()
        self.lbl_ksize_val.setText(f"{ksize} x {ksize}")

        filter_idx = self.cb_filter_type.currentIndex()
        sigma = self.slider_sigma.value() / 10.0
        self.lbl_sigma_val.setText(f"{sigma:.1f}")

        # Disable sigma for mean/median
        is_gaussian = (filter_idx == 0)
        self.slider_sigma.setEnabled(is_gaussian)
        self.lbl_sigma_title.setEnabled(is_gaussian)
        self.lbl_sigma_val.setEnabled(is_gaussian)

        if not self.chk_filter_preview.isChecked():
            self.cancel_preview_requested.emit()
            return

        if self._base_image is None:
            return

        if filter_idx == 0:  # Gaussian
            res = ImageProcessor.gaussian_blur(self._base_image, ksize=ksize, sigma=sigma)
        elif filter_idx == 1:  # Mean
            res = ImageProcessor.mean_blur(self._base_image, ksize=ksize)
        else:  # Median
            # Median ksize must be odd and >= 3
            actual_k = max(3, ksize)
            if actual_k % 2 == 0:
                actual_k += 1
            res = ImageProcessor.median_blur(self._base_image, ksize=actual_k)

        self._current_preview_img = res
        self._is_previewing = True
        self.preview_requested.emit(res)

    def _on_apply_filter(self):
        if self._current_preview_img is None:
            self._on_filter_params_changed()

        if self._current_preview_img is not None:
            f_name = self.cb_filter_type.currentText().split()[0]
            ksize = self._get_current_ksize()
            self.apply_requested.emit(self._current_preview_img, f"{f_name} (核:{ksize})")
            self._current_preview_img = None
            self._is_previewing = False

    def _on_cancel_filter(self):
        self._current_preview_img = None
        self._is_previewing = False
        self.cancel_preview_requested.emit()

    # -------------------------------------------------------------
    # 4. Edge Detection & Morphology Tab
    # -------------------------------------------------------------
    def _create_edge_morph_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Edge Detection Group
        edge_group = QGroupBox("🔍 边缘提取 (Edge Detection)")
        eg_layout = QVBoxLayout(edge_group)

        self.cb_edge_type = QComboBox()
        self.cb_edge_type.addItems(["Canny 边缘检测", "Sobel 梯度边缘"])
        self.cb_edge_type.currentIndexChanged.connect(self._on_edge_params_changed)
        eg_layout.addWidget(self.cb_edge_type)

        # Canny sliders
        self.lbl_canny_t1 = QLabel("Canny 阈值1 (Low: 50):")
        eg_layout.addWidget(self.lbl_canny_t1)
        self.slider_canny_t1 = QSlider(Qt.Orientation.Horizontal)
        self.slider_canny_t1.setRange(0, 255)
        self.slider_canny_t1.setValue(50)
        self.slider_canny_t1.valueChanged.connect(self._on_edge_params_changed)
        eg_layout.addWidget(self.slider_canny_t1)

        self.lbl_canny_t2 = QLabel("Canny 阈值2 (High: 150):")
        eg_layout.addWidget(self.lbl_canny_t2)
        self.slider_canny_t2 = QSlider(Qt.Orientation.Horizontal)
        self.slider_canny_t2.setRange(0, 255)
        self.slider_canny_t2.setValue(150)
        self.slider_canny_t2.valueChanged.connect(self._on_edge_params_changed)
        eg_layout.addWidget(self.slider_canny_t2)

        # Sobel controls
        self.cb_sobel_mode = QComboBox()
        self.cb_sobel_mode.addItems(["XY 综合梯度", "X 水平梯度", "Y 垂直梯度"])
        self.cb_sobel_mode.currentIndexChanged.connect(self._on_edge_params_changed)
        self.cb_sobel_mode.setVisible(False)
        eg_layout.addWidget(self.cb_sobel_mode)

        self.btn_apply_edge = QPushButton("✔ 应用边缘检测")
        self.btn_apply_edge.clicked.connect(self._on_apply_edge)
        eg_layout.addWidget(self.btn_apply_edge)

        layout.addWidget(edge_group)

        # Morphology Group
        morph_group = QGroupBox("🧱 形态学操作 (Morphology)")
        mg_layout = QVBoxLayout(morph_group)

        self.cb_morph_type = QComboBox()
        self.cb_morph_type.addItems(["膨胀 (Dilate)", "腐蚀 (Erode)"])
        self.cb_morph_type.currentIndexChanged.connect(self._on_morph_params_changed)
        mg_layout.addWidget(self.cb_morph_type)

        # Kernel size
        mg_layout.addWidget(QLabel("核大小 (Kernel Size):"))
        self.sp_morph_ksize = QSpinBox()
        self.sp_morph_ksize.setRange(1, 31)
        self.sp_morph_ksize.setSingleStep(2)
        self.sp_morph_ksize.setValue(3)
        self.sp_morph_ksize.valueChanged.connect(self._on_morph_params_changed)
        mg_layout.addWidget(self.sp_morph_ksize)

        # Iterations
        mg_layout.addWidget(QLabel("迭代次数 (Iterations):"))
        self.sp_morph_iters = QSpinBox()
        self.sp_morph_iters.setRange(1, 10)
        self.sp_morph_iters.setValue(1)
        self.sp_morph_iters.valueChanged.connect(self._on_morph_params_changed)
        mg_layout.addWidget(self.sp_morph_iters)

        self.btn_apply_morph = QPushButton("✔ 应用形态学")
        self.btn_apply_morph.clicked.connect(self._on_apply_morph)
        mg_layout.addWidget(self.btn_apply_morph)

        layout.addWidget(morph_group)

        # Cancel preview
        self.btn_cancel_edge_morph = QPushButton("✖ 取消当前预览")
        self.btn_cancel_edge_morph.clicked.connect(self._on_cancel_edge_morph)
        layout.addWidget(self.btn_cancel_edge_morph)

        layout.addStretch()
        return widget

    def _on_edge_params_changed(self):
        is_canny = (self.cb_edge_type.currentIndex() == 0)
        self.lbl_canny_t1.setVisible(is_canny)
        self.slider_canny_t1.setVisible(is_canny)
        self.lbl_canny_t2.setVisible(is_canny)
        self.slider_canny_t2.setVisible(is_canny)
        self.cb_sobel_mode.setVisible(not is_canny)

        t1 = self.slider_canny_t1.value()
        t2 = self.slider_canny_t2.value()
        self.lbl_canny_t1.setText(f"Canny 阈值1 (Low: {t1}):")
        self.lbl_canny_t2.setText(f"Canny 阈值2 (High: {t2}):")

        if self._base_image is None:
            return

        if is_canny:
            res = ImageProcessor.canny_edge(self._base_image, threshold1=t1, threshold2=t2)
        else:
            sobel_modes = ["both", "x", "y"]
            mode = sobel_modes[self.cb_sobel_mode.currentIndex()]
            res = ImageProcessor.sobel_edge(self._base_image, ksize=3, mode=mode)

        self._current_preview_img = res
        self._is_previewing = True
        self.preview_requested.emit(res)

    def _on_apply_edge(self):
        if self._current_preview_img is None:
            self._on_edge_params_changed()

        if self._current_preview_img is not None:
            name = "Canny 边缘" if self.cb_edge_type.currentIndex() == 0 else "Sobel 边缘"
            self.apply_requested.emit(self._current_preview_img, name)
            self._current_preview_img = None
            self._is_previewing = False

    def _on_morph_params_changed(self):
        if self._base_image is None:
            return

        op_type = "dilate" if self.cb_morph_type.currentIndex() == 0 else "erode"
        ksize = self.sp_morph_ksize.value()
        if ksize % 2 == 0:
            ksize += 1
            self.sp_morph_ksize.blockSignals(True)
            self.sp_morph_ksize.setValue(ksize)
            self.sp_morph_ksize.blockSignals(False)

        iters = self.sp_morph_iters.value()

        res = ImageProcessor.morphology_operation(
            self._base_image, op_type=op_type, ksize=ksize, iterations=iters
        )
        self._current_preview_img = res
        self._is_previewing = True
        self.preview_requested.emit(res)

    def _on_apply_morph(self):
        if self._current_preview_img is None:
            self._on_morph_params_changed()

        if self._current_preview_img is not None:
            op_name = "膨胀 (Dilate)" if self.cb_morph_type.currentIndex() == 0 else "腐蚀 (Erode)"
            self.apply_requested.emit(self._current_preview_img, f"{op_name} (核:{self.sp_morph_ksize.value()})")
            self._current_preview_img = None
            self._is_previewing = False

    def _on_cancel_edge_morph(self):
        self._current_preview_img = None
        self._is_previewing = False
        self.cancel_preview_requested.emit()

    # -------------------------------------------------------------
    # 5. Caliper (卡尺测量) Tab
    # -------------------------------------------------------------
    def _create_caliper_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(6)
        layout.setContentsMargins(4, 4, 4, 4)

        self.chk_caliper_mode = QCheckBox("手动绘制卡尺 (F7)")
        self.chk_caliper_mode.setToolTip(
            "勾选后左键拖拽画带方向的卡尺线段；Esc 退出模式，Del 删除选中卡尺"
        )
        self.chk_caliper_mode.toggled.connect(self.caliper_mode_changed.emit)
        layout.addWidget(self.chk_caliper_mode)

        self.btn_caliper_clear = QPushButton("🧹 清除全部卡尺")
        self.btn_caliper_clear.clicked.connect(self.caliper_clear_requested.emit)
        layout.addWidget(self.btn_caliper_clear)

        self.lbl_caliper_current = QLabel("未选中卡尺")
        self.lbl_caliper_current.setStyleSheet("color: #4db8ff; font-weight: bold;")
        layout.addWidget(self.lbl_caliper_current)

        self.caliper_params_group = QGroupBox("当前卡尺参数（每个卡尺独立）")
        pg = QVBoxLayout(self.caliper_params_group)
        pg.setSpacing(4)

        pg.addWidget(QLabel("边缘选择:"))
        self.cb_caliper_mode = QComboBox()
        self.cb_caliper_mode.addItems(
            ["首边 (First)", "最强边 (Strongest)", "所有边 (All)", "边缘对 (Pair)"]
        )
        self.cb_caliper_mode.currentIndexChanged.connect(self._on_caliper_params_changed)
        pg.addWidget(self.cb_caliper_mode)

        pg.addWidget(QLabel("极性:"))
        self.cb_caliper_polarity = QComboBox()
        self.cb_caliper_polarity.addItems(["亮到暗 (Bright→Dark)", "暗到亮 (Dark→Bright)"])
        self.cb_caliper_polarity.currentIndexChanged.connect(self._on_caliper_params_changed)
        pg.addWidget(self.cb_caliper_polarity)

        # 边缘对专用参数（仅边缘对模式显示）
        self.caliper_pair_widget = QWidget()
        pair_layout = QVBoxLayout(self.caliper_pair_widget)
        pair_layout.setContentsMargins(0, 0, 0, 0)
        pair_layout.setSpacing(4)

        pair_layout.addWidget(QLabel("配对类型:"))
        self.cb_caliper_pair_type = QComboBox()
        self.cb_caliper_pair_type.addItems(
            ["亮带 (暗→亮→暗)", "暗带 (亮→暗→亮)"]
        )
        self.cb_caliper_pair_type.setToolTip(
            "亮带：沿搜索方向先暗到亮、再亮到暗；暗带：先亮到暗、再暗到亮"
        )
        self.cb_caliper_pair_type.currentIndexChanged.connect(
            self._on_caliper_params_changed
        )
        pair_layout.addWidget(self.cb_caliper_pair_type)

        pair_layout.addWidget(QLabel("最小宽度 (px):"))
        self.sp_caliper_min_width = QSpinBox()
        self.sp_caliper_min_width.setRange(1, 1000)
        self.sp_caliper_min_width.setValue(1)
        self.sp_caliper_min_width.valueChanged.connect(
            self._on_caliper_min_width_changed
        )
        pair_layout.addWidget(self.sp_caliper_min_width)

        pair_layout.addWidget(QLabel("最大宽度 (px):"))
        self.sp_caliper_max_width = QSpinBox()
        self.sp_caliper_max_width.setRange(1, 1000)
        self.sp_caliper_max_width.setValue(50)
        self.sp_caliper_max_width.valueChanged.connect(
            self._on_caliper_max_width_changed
        )
        pair_layout.addWidget(self.sp_caliper_max_width)

        pair_layout.addWidget(QLabel("最大中心偏移 (0=不限):"))
        self.sp_caliper_center_offset = QSpinBox()
        self.sp_caliper_center_offset.setRange(0, 1000)
        self.sp_caliper_center_offset.setValue(0)
        self.sp_caliper_center_offset.setToolTip(
            "配对中心沿卡尺线到线段中点的最大距离（像素）；0 表示不限制"
        )
        self.sp_caliper_center_offset.valueChanged.connect(
            self._on_caliper_params_changed
        )
        pair_layout.addWidget(self.sp_caliper_center_offset)

        pg.addWidget(self.caliper_pair_widget)

        pg.addWidget(QLabel("灰度差阈值 (0-255):"))
        th_row = QHBoxLayout()
        self.slider_caliper_threshold = QSlider(Qt.Orientation.Horizontal)
        self.slider_caliper_threshold.setRange(0, 255)
        self.slider_caliper_threshold.setValue(20)
        self.slider_caliper_threshold.setToolTip(
            "阈值直接与原始条带均值剖面 i-k / i+k 两点的灰度差比较（单位灰度级）；"
            "平滑窗口仅用于梯度峰定位与亚像素，不压低该阈值"
        )
        self.lbl_caliper_threshold_val = QLabel("20")
        th_row.addWidget(self.slider_caliper_threshold)
        th_row.addWidget(self.lbl_caliper_threshold_val)
        pg.addLayout(th_row)
        self.slider_caliper_threshold.valueChanged.connect(self._on_caliper_params_changed)

        pg.addWidget(QLabel("投影宽度 (px, 1-51):"))
        self.sp_caliper_width = QSpinBox()
        self.sp_caliper_width.setRange(1, 51)
        self.sp_caliper_width.setValue(10)
        self.sp_caliper_width.setToolTip(
            "垂直于搜索方向的条带宽度：条带内多行灰度均值投影；1 = 单线采样"
        )
        self.sp_caliper_width.valueChanged.connect(self._on_caliper_params_changed)
        pg.addWidget(self.sp_caliper_width)

        pg.addWidget(QLabel("对比跨度 k (1-10):"))
        self.sp_caliper_span = QSpinBox()
        self.sp_caliper_span.setRange(1, 10)
        self.sp_caliper_span.setValue(1)
        self.sp_caliper_span.setToolTip(
            "比较原始剖面 i-k 与 i+k 的灰度差；k=1 即 i-1/i+1，k 越大越能跨过宽过渡区"
        )
        self.sp_caliper_span.valueChanged.connect(self._on_caliper_params_changed)
        pg.addWidget(self.sp_caliper_span)

        pg.addWidget(QLabel("平滑窗口 (奇数 1-15):"))
        self.sp_caliper_smooth = QSpinBox()
        self.sp_caliper_smooth.setRange(1, 15)
        self.sp_caliper_smooth.setSingleStep(2)
        self.sp_caliper_smooth.setValue(3)
        self.sp_caliper_smooth.setToolTip(
            "沿剖面方向的 1D 高斯核点数（1 = 不平滑）；仅用于峰定位/亚像素，不改变灰度差阈值"
        )
        self.sp_caliper_smooth.valueChanged.connect(self._on_caliper_smooth_changed)
        pg.addWidget(self.sp_caliper_smooth)

        layout.addWidget(self.caliper_params_group)

        layout.addWidget(QLabel("1D 剖面 (灰 / 灰度差):"))
        self.caliper_profile = CaliperProfileWidget()
        layout.addWidget(self.caliper_profile)

        self.lbl_caliper_status = QLabel("未选中卡尺")
        self.lbl_caliper_status.setWordWrap(True)
        self.lbl_caliper_status.setStyleSheet("color: #ffca28; font-weight: bold;")
        layout.addWidget(self.lbl_caliper_status)

        self.lbl_caliper_pair_info = QLabel("")
        self.lbl_caliper_pair_info.setWordWrap(True)
        self.lbl_caliper_pair_info.setStyleSheet("color: #4dd0e1; font-weight: bold;")
        self.lbl_caliper_pair_info.setVisible(False)
        layout.addWidget(self.lbl_caliper_pair_info)

        self.tbl_caliper = QTableWidget(0, 5)
        self.tbl_caliper.setHorizontalHeaderLabels(["#", "X", "Y", "灰度", "灰度差"])
        self.tbl_caliper.verticalHeader().setVisible(False)
        self.tbl_caliper.verticalHeader().setDefaultSectionSize(22)
        self.tbl_caliper.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_caliper.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.tbl_caliper.setMinimumHeight(90)
        header = self.tbl_caliper.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for column in range(1, 5):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.tbl_caliper, stretch=1)

        layout.addStretch()
        self._update_caliper_mode_widgets()
        scroll.setWidget(widget)
        return scroll

    def _update_caliper_mode_widgets(self):
        is_pair = self.cb_caliper_mode.currentIndex() == 3
        if hasattr(self, "caliper_pair_widget"):
            self.caliper_pair_widget.setVisible(is_pair)
        if hasattr(self, "cb_caliper_polarity"):
            self.cb_caliper_polarity.setEnabled(not is_pair)
            self.cb_caliper_polarity.setToolTip(
                "边缘对模式下方向由配对类型决定" if is_pair else ""
            )

    def _on_caliper_min_width_changed(self, *args):
        if not self._caliper_params_loading:
            min_v = self.sp_caliper_min_width.value()
            if min_v > self.sp_caliper_max_width.value():
                self.sp_caliper_max_width.blockSignals(True)
                self.sp_caliper_max_width.setValue(min_v)
                self.sp_caliper_max_width.blockSignals(False)
        self._on_caliper_params_changed()

    def _on_caliper_max_width_changed(self, *args):
        if not self._caliper_params_loading:
            max_v = self.sp_caliper_max_width.value()
            if max_v < self.sp_caliper_min_width.value():
                self.sp_caliper_min_width.blockSignals(True)
                self.sp_caliper_min_width.setValue(max_v)
                self.sp_caliper_min_width.blockSignals(False)
        self._on_caliper_params_changed()

    def sync_caliper_mode_checkbox(self, checked: bool):
        previous = self.chk_caliper_mode.blockSignals(True)
        self.chk_caliper_mode.setChecked(bool(checked))
        self.chk_caliper_mode.blockSignals(previous)

    def set_caliper_enabled(self, enabled: bool):
        self.chk_caliper_mode.setEnabled(bool(enabled))
        self.btn_caliper_clear.setEnabled(bool(enabled))

    def caliper_params(self) -> CaliperParams:
        modes = [MODE_FIRST, MODE_STRONGEST, MODE_ALL, MODE_PAIR]
        mode_index = min(max(self.cb_caliper_mode.currentIndex(), 0), len(modes) - 1)
        polarity = (
            POLARITY_DARK_TO_BRIGHT
            if self.cb_caliper_polarity.currentIndex() == 1
            else POLARITY_BRIGHT_TO_DARK
        )
        pair_type = (
            PAIR_DARK_BAND
            if self.cb_caliper_pair_type.currentIndex() == 1
            else PAIR_BRIGHT_BAND
        )
        return CaliperParams(
            mode=modes[mode_index],
            polarity=polarity,
            threshold=float(self.slider_caliper_threshold.value()),
            smooth=int(self.sp_caliper_smooth.value()),
            width=int(self.sp_caliper_width.value()),
            span=int(self.sp_caliper_span.value()),
            pair_type=pair_type,
            min_width=int(self.sp_caliper_min_width.value()),
            max_width=int(self.sp_caliper_max_width.value()),
            max_center_offset=int(self.sp_caliper_center_offset.value()),
        ).normalized()

    def _set_caliper_params_widgets(self, params: CaliperParams):
        self._caliper_params_loading = True
        try:
            mode_map = {MODE_FIRST: 0, MODE_STRONGEST: 1, MODE_ALL: 2, MODE_PAIR: 3}
            self.cb_caliper_mode.setCurrentIndex(mode_map.get(params.mode, 0))
            self.cb_caliper_polarity.setCurrentIndex(
                1 if params.polarity == POLARITY_DARK_TO_BRIGHT else 0
            )
            threshold = int(round(params.threshold))
            self.slider_caliper_threshold.setValue(threshold)
            self.lbl_caliper_threshold_val.setText(str(threshold))
            self.sp_caliper_smooth.setValue(int(params.smooth))
            self.sp_caliper_width.setValue(int(params.width))
            self.sp_caliper_span.setValue(int(params.span))
            self.cb_caliper_pair_type.setCurrentIndex(
                1 if params.pair_type == PAIR_DARK_BAND else 0
            )
            self.sp_caliper_min_width.setValue(int(params.min_width))
            self.sp_caliper_max_width.setValue(int(params.max_width))
            self.sp_caliper_center_offset.setValue(int(params.max_center_offset))
        finally:
            self._caliper_params_loading = False
        self._update_caliper_mode_widgets()

    def _on_caliper_smooth_changed(self, value: int):
        if value % 2 == 0:
            fixed = min(15, value + 1)
            self.sp_caliper_smooth.blockSignals(True)
            self.sp_caliper_smooth.setValue(fixed)
            self.sp_caliper_smooth.blockSignals(False)
        self._on_caliper_params_changed()

    def _on_caliper_params_changed(self, *args):
        self._update_caliper_mode_widgets()
        threshold = self.slider_caliper_threshold.value()
        self.lbl_caliper_threshold_val.setText(str(threshold))
        if self._caliper_params_loading:
            return
        if self._caliper_active is None:
            return
        self.caliper_params_changed.emit(self.caliper_params())

    def set_caliper_selection(self, active, params, result, label: str = ""):
        """由主窗口调用：切换当前选中卡尺并刷新参数/结果。"""
        self._caliper_active = active
        enabled = active is not None
        self.caliper_params_group.setEnabled(enabled)
        if not enabled:
            self.lbl_caliper_current.setText("未选中卡尺")
            self.caliper_profile.set_result(None)
            self.tbl_caliper.setRowCount(0)
            self.lbl_caliper_pair_info.setVisible(False)
            self.lbl_caliper_pair_info.setText("")
            self.lbl_caliper_status.setText("未选中卡尺（在画布上点击卡尺线查看参数与结果）")
            return
        self.lbl_caliper_current.setText(f"{label or '卡尺'}（参数独立）")
        if params is not None:
            self._set_caliper_params_widgets(params)
        self.update_caliper_result(result, label)

    def update_caliper_result(self, result, label: str = ""):
        self.caliper_profile.set_result(result)
        self.tbl_caliper.setRowCount(0)
        self.lbl_caliper_pair_info.setVisible(False)
        self.lbl_caliper_pair_info.setText("")
        if result is None:
            self.lbl_caliper_status.setText(f"{label} 未检测".strip())
            return

        for edge in result.selected:
            row = self.tbl_caliper.rowCount()
            self.tbl_caliper.insertRow(row)
            cells = [
                str(edge.index),
                f"{edge.x:.2f}",
                f"{edge.y:.2f}",
                f"{edge.gray:.1f}",
                f"{edge.contrast:.1f}",
            ]
            for column, text in enumerate(cells):
                cell = QTableWidgetItem(text)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.tbl_caliper.setItem(row, column, cell)

        pair = result.selected_pair
        miss_default = result.message in (
            None,
            "",
            "未找到符合条件的边",
            "未找到符合条件的边缘对",
        )
        if result.found and pair is not None:
            self.lbl_caliper_pair_info.setText(
                f"宽度 {pair.width:.2f}px | 中心 ({pair.center_x:.2f}, "
                f"{pair.center_y:.2f}) | 中心偏移 {pair.center_offset:.2f}px"
            )
            self.lbl_caliper_pair_info.setVisible(True)
            self.lbl_caliper_status.setText(
                f"{label} 边缘对 | 宽度 {pair.width:.2f}px | "
                f"中心 ({pair.center_x:.2f}, {pair.center_y:.2f}) | "
                f"阈值 {result.params.threshold:g} | 宽 {result.params.width}px | "
                f"k={result.params.span}"
            )
        elif result.found and result.selected:
            first = result.selected[0]
            self.lbl_caliper_status.setText(
                f"{label} 选中 {len(result.selected)} / 候选 {len(result.candidates)} | "
                f"({first.x:.2f}, {first.y:.2f}) | 灰度差 {first.contrast:.1f} | "
                f"阈值 {result.params.threshold:g} | 宽 {result.params.width}px | "
                f"k={result.params.span}"
            )
        elif result.positions.size < 2 or result.length <= 1e-6 or not miss_default:
            self.lbl_caliper_status.setText(
                f"{label} {result.message or '未找到符合条件的边'}".strip()
            )
        else:
            self.lbl_caliper_status.setText(
                f"{label} {self._format_caliper_miss_hint(result)}".strip()
            )

    @staticmethod
    def _format_caliper_miss_hint(result) -> str:
        """未找到边/边缘对时提示：阈值偏高时的可命中阈值，或无匹配结构。"""
        threshold = result.params.threshold
        best = result.min_hit_threshold
        if result.params.mode == MODE_PAIR:
            if best is not None:
                best = float(best)
                limit = max(0, int(math.floor(best + 1e-9)))
                return (
                    f"未找到边缘对：阈值 {threshold:g} 偏高；满足配对条件的最大弱边"
                    f"灰度差 {best:.2f}，阈值降到 ≤{limit} 可命中"
                )
            return (
                "未找到边缘对：没有符合配对类型/宽度范围/中心偏移的相邻边缘"
                f"（剖面最大灰度差 {float(result.max_contrast):.2f}）"
            )
        if best is not None:
            best = float(best)
            limit = max(0, int(math.floor(best + 1e-9)))
            return (
                f"未找到边：阈值 {threshold:g} 偏高；满足极性的最大灰度差 "
                f"{best:.2f}，阈值降到 ≤{limit} 可命中"
            )
        return (
            f"未找到边：当前极性无灰度差峰（剖面最大灰度差 "
            f"{float(result.max_contrast):.2f}），可尝试切换极性"
        )

    def set_caliper_status(self, text: str):
        self.lbl_caliper_status.setText(text)

    # -------------------------------------------------------------
    # 6. QR Code Tab
    # -------------------------------------------------------------
    def _create_qr_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(6)

        self.btn_qr_detect = QPushButton("🔍 识别二维码 (F5)")
        self.btn_qr_detect.clicked.connect(
            lambda: self.qr_detect_requested.emit(self.chk_qr_only_roi.isChecked())
        )
        layout.addWidget(self.btn_qr_detect)

        roi_row = QHBoxLayout()
        self.chk_qr_roi_mode = QCheckBox("手动框选 (F6)")
        self.chk_qr_roi_mode.toggled.connect(self.qr_roi_mode_changed.emit)
        self.chk_qr_only_roi = QCheckBox("仅框内")
        self.chk_qr_only_roi.setChecked(True)
        self.chk_qr_only_roi.setToolTip(
            "勾选：只识别框选区域；未命中时仍会回退到全图，避免漏检"
        )
        roi_row.addWidget(self.chk_qr_roi_mode)
        roi_row.addWidget(self.chk_qr_only_roi)
        layout.addLayout(roi_row)

        self.btn_qr_clear = QPushButton("🧹 清除框与标注")
        self.btn_qr_clear.clicked.connect(self.qr_clear_requested.emit)
        layout.addWidget(self.btn_qr_clear)

        params_group = QGroupBox("解码参数")
        pg = QVBoxLayout(params_group)
        self.chk_qr_rotate = QCheckBox("尝试旋转 (try_rotate)")
        self.chk_qr_rotate.setChecked(True)
        self.chk_qr_downscale = QCheckBox("尝试降采样 (try_downscale)")
        self.chk_qr_downscale.setChecked(False)
        self.chk_qr_downscale.setToolTip("加速但可能丢失小码，默认关闭")
        self.chk_qr_upscale = QCheckBox("小图自动放大重试")
        self.chk_qr_upscale.setChecked(True)
        self.chk_qr_qr_only = QCheckBox("仅解码二维码格式")
        self.chk_qr_qr_only.setChecked(True)
        for chk in (
            self.chk_qr_rotate,
            self.chk_qr_downscale,
            self.chk_qr_upscale,
            self.chk_qr_qr_only,
        ):
            pg.addWidget(chk)
        layout.addWidget(params_group)

        extract_group = QGroupBox("内容提取（可选）")
        eg = QVBoxLayout(extract_group)
        self.edt_qr_regex = QLineEdit()
        self.edt_qr_regex.setPlaceholderText(r"正则，例：(\d{8,}) 或 SN\d+，留空则用原文")
        self.edt_qr_regex.setToolTip(
            "对解码文本做正则匹配，取第 1 个分组；结果用于表格显示、复制与导出"
        )
        eg.addWidget(self.edt_qr_regex)
        layout.addWidget(extract_group)

        self.lbl_qr_status = QLabel("未识别")
        self.lbl_qr_status.setWordWrap(True)
        self.lbl_qr_status.setStyleSheet("color: #1565c0; font-weight: bold;")
        layout.addWidget(self.lbl_qr_status)

        self.tbl_qr = QTableWidget(0, 3)
        self.tbl_qr.setHorizontalHeaderLabels(["内容", "位置", "耗时"])
        self.tbl_qr.verticalHeader().setVisible(False)
        self.tbl_qr.verticalHeader().setDefaultSectionSize(22)
        self.tbl_qr.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.tbl_qr.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.tbl_qr.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.tbl_qr.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_qr.itemDoubleClicked.connect(self._on_qr_row_double_clicked)
        layout.addWidget(self.tbl_qr, stretch=1)

        action_row = QHBoxLayout()
        self.btn_qr_copy = QPushButton("📋 复制")
        self.btn_qr_copy.clicked.connect(self._on_qr_copy)
        self.btn_qr_export = QPushButton("💾 CSV")
        self.btn_qr_export.clicked.connect(self._on_qr_export_csv)
        self.btn_qr_diag = QPushButton("🩺 诊断")
        self.btn_qr_diag.clicked.connect(self._on_qr_show_diagnostics)
        action_row.addWidget(self.btn_qr_copy)
        action_row.addWidget(self.btn_qr_export)
        action_row.addWidget(self.btn_qr_diag)
        layout.addLayout(action_row)

        self.btn_qr_burn = QPushButton("🖌 标注到图像（可撤销）")
        self.btn_qr_burn.setToolTip("把选框与识别文本画进像素，写入操作历史，可 Ctrl+Z 撤销")
        self.btn_qr_burn.clicked.connect(self.qr_apply_annotation_requested.emit)
        layout.addWidget(self.btn_qr_burn)

        layout.addStretch()
        return widget

    def qr_extract_regex(self) -> str:
        return self.edt_qr_regex.text().strip() if hasattr(self, "edt_qr_regex") else ""

    # ---------------- QR: parameter / state plumbing ----------------
    def qr_params(self) -> dict:
        formats = None
        if self.chk_qr_qr_only.isChecked():
            try:
                from core.qr_decoder import qr_only_formats

                formats = qr_only_formats()
            except (ImportError, ValueError):
                try:
                    from ..core.qr_decoder import qr_only_formats

                    formats = qr_only_formats()
                except Exception:
                    formats = None
        return {
            "try_rotate": self.chk_qr_rotate.isChecked(),
            "try_downscale": self.chk_qr_downscale.isChecked(),
            "upscale_small": self.chk_qr_upscale.isChecked(),
            "formats": formats,
        }

    def set_qr_source_file(self, path: Optional[str]):
        self._qr_source_file = path or ""

    def set_qr_enabled(self, enabled: bool):
        for btn in (
            self.btn_qr_detect,
            self.btn_qr_clear,
            self.chk_qr_roi_mode,
            self.chk_qr_only_roi,
        ):
            btn.setEnabled(enabled)

    def set_qr_status(self, text: str):
        self.lbl_qr_status.setText(text)

    def set_qr_diagnostics(
        self, diagnostics: dict, variants: list, elapsed_ms: float
    ):
        self._qr_diagnostics = dict(diagnostics or {})
        self._qr_variants = list(variants or [])
        self._qr_elapsed_ms = float(elapsed_ms or 0.0)

    def set_qr_results(self, results):
        self._qr_results = list(results or [])
        self.tbl_qr.setRowCount(0)
        for index, res in enumerate(self._qr_results):
            row = self.tbl_qr.rowCount()
            self.tbl_qr.insertRow(row)

            display = res.extracted or res.text
            text_item = QTableWidgetItem(display)
            text_item.setToolTip(
                f"原文: {res.text}\n提取: {res.extracted or '(未提取)'}\n"
                f"格式: {res.format}\n引擎: {res.engine}\n变体: {res.variant}\n"
                f"选区: {'整图' if res.roi_index < 0 else res.roi_index + 1}"
            )
            bx, by, bw, bh = res.bbox
            pos_item = QTableWidgetItem(f"{bx},{by} {bw}×{bh}")
            ms_item = QTableWidgetItem(f"{res.elapsed_ms:.1f}")

            self.tbl_qr.setItem(row, 0, text_item)
            self.tbl_qr.setItem(row, 1, pos_item)
            self.tbl_qr.setItem(row, 2, ms_item)

    def _on_qr_row_double_clicked(self, item):
        self.qr_locate_requested.emit(item.row())

    def _on_qr_copy(self):
        if not self._qr_results:
            self.set_qr_status("没有可复制的结果")
            return
        text = "\n".join(res.extracted or res.text for res in self._qr_results)
        QApplication.clipboard().setText(text)
        self.set_qr_status(f"已复制 {len(self._qr_results)} 条到剪贴板")

    def _on_qr_export_csv(self):
        if not self._qr_results:
            self.set_qr_status("没有可导出的结果")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出识别结果", "qr_results.csv", "CSV 文件 (*.csv)"
        )
        if not path:
            return
        try:
            # utf-8-sig 保证 Excel 打开中文不乱码
            with open(path, "w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    [
                        "index",
                        "text",
                        "extracted",
                        "format",
                        "x",
                        "y",
                        "w",
                        "h",
                        "engine",
                        "elapsed_ms",
                        "source_file",
                        "roi_index",
                    ]
                )
                for index, res in enumerate(self._qr_results):
                    bx, by, bw, bh = res.bbox
                    writer.writerow(
                        [
                            index + 1,
                            res.text,
                            res.extracted,
                            res.format,
                            bx,
                            by,
                            bw,
                            bh,
                            res.engine,
                            f"{res.elapsed_ms:.2f}",
                            res.source_file or self._qr_source_file,
                            res.roi_index,
                        ]
                    )
            self.set_qr_status(f"已导出 {len(self._qr_results)} 条到 {path}")
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))

    def _on_qr_show_diagnostics(self):
        if not self._qr_variants and not self._qr_diagnostics:
            QMessageBox.information(self, "诊断", "还没有执行过识别。")
            return
        dialog = QRDiagnosticDialog(
            self._qr_variants, self._qr_diagnostics, self._qr_elapsed_ms, self
        )
        dialog.exec()

    # -------------------------------------------------------------
    # General Tab Switching and Reset
    # -------------------------------------------------------------
    def _on_tab_changed(self, index: int):
        # Cancel any active preview when switching tabs to avoid stale preview confusion
        if self._is_previewing:
            self._is_previewing = False
            self._current_preview_img = None
            self.cancel_preview_requested.emit()

    def _reset_all_sliders_silent(self):
        self.slider_brightness.blockSignals(True)
        self.slider_contrast.blockSignals(True)
        self.slider_brightness.setValue(0)
        self.slider_contrast.setValue(0)
        self.lbl_brightness_val.setText("0")
        self.lbl_contrast_val.setText("0")
        self.slider_brightness.blockSignals(False)
        self.slider_contrast.blockSignals(False)


class QRDiagnosticDialog(QDialog):
    """失败诊断窗口：展示每个预处理变体及其命中数量。

    识别不出来的时候，先看这里能判断是"码根本不在图里"还是
    "某个预处理把码搞坏了"，比反复猜阈值有效得多。
    """

    def __init__(self, variants, diagnostics, elapsed_ms: float, parent=None):
        super().__init__(parent)
        self.setWindowTitle("二维码识别诊断")
        self.resize(780, 580)

        layout = QVBoxLayout(self)
        summary = QLabel(
            f"总耗时 {elapsed_ms:.1f} ms | 预处理变体 {len(variants)} 个 | "
            "命中数 > 0 的变体为绿色"
        )
        layout.addWidget(summary)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        grid = QGridLayout(content)
        grid.setSpacing(8)

        if not variants:
            grid.addWidget(QLabel("未记录到预处理变体（可能未执行识别）。"), 0, 0)

        for index, entry in enumerate(variants):
            try:
                name, image = entry
            except Exception:
                continue
            hits = diagnostics.get(name, 0)
            cell = QWidget()
            cell_layout = QVBoxLayout(cell)
            cell_layout.setContentsMargins(2, 2, 2, 2)

            title = QLabel(f"{name}   命中 {hits}")
            title.setStyleSheet(
                "color: #2e7d32; font-weight: bold;"
                if hits
                else "color: #b71c1c;"
            )
            cell_layout.addWidget(title)

            preview = QLabel()
            preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            preview.setMinimumSize(150, 110)
            try:
                pixmap = cv_to_qpixmap(image)
                if not pixmap.isNull():
                    preview.setPixmap(
                        pixmap.scaled(
                            230,
                            170,
                            Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        )
                    )
            except Exception:
                preview.setText("预览失败")
            cell_layout.addWidget(preview)

            grid.addWidget(cell, index // 3, index % 3)

        scroll.setWidget(content)
        layout.addWidget(scroll, stretch=1)

        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn)

