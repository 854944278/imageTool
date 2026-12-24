"""
Control panel sidebar containing image processing adjustments, caliper measurement,
and QR code inspection controls. Organized into three clear top-level tabs.
"""

from typing import Optional
import csv
import math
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
    QStackedWidget,
    QButtonGroup,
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
    from algo.caliper import (
        CaliperParams,
        MODE_FIRST,
        MODE_STRONGEST,
        MODE_ALL,
        MODE_PAIR,
        PAIR_BRIGHT_BAND,
        PAIR_DARK_BAND,
        PAIR_SCORE_STRONGEST,
        PAIR_SCORE_NEAREST_CENTER,
        PAIR_SCORE_TARGET_WIDTH,
        POLARITY_BRIGHT_TO_DARK,
        POLARITY_DARK_TO_BRIGHT,
    )
except (ImportError, ValueError):
    from ..algo.caliper import (
        CaliperParams,
        MODE_FIRST,
        MODE_STRONGEST,
        MODE_ALL,
        MODE_PAIR,
        PAIR_BRIGHT_BAND,
        PAIR_DARK_BAND,
        PAIR_SCORE_STRONGEST,
        PAIR_SCORE_NEAREST_CENTER,
        PAIR_SCORE_TARGET_WIDTH,
        POLARITY_BRIGHT_TO_DARK,
        POLARITY_DARK_TO_BRIGHT,
    )


def _make_card(parent: Optional[QWidget] = None) -> QFrame:
    card = QFrame(parent)
    card.setProperty("card", True)
    return card


def _make_section_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setProperty("sectionTitle", True)
    return lbl


def _make_muted_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setProperty("muted", True)
    return lbl


def _make_divider() -> QFrame:
    line = QFrame()
    line.setProperty("divider", True)
    return line


class ControlPanel(QWidget):
    """右侧主控面板：顶层精简为「图像处理 / 卡尺测量 / 二维码」三个清晰页签。"""

    # Signal when processing preview is generated: (preview_img)
    preview_requested = pyqtSignal(object)
    # Signal when processing is confirmed: (committed_img, description)
    apply_requested = pyqtSignal(object, str)
    # Signal to cancel preview and revert to current base image
    cancel_preview_requested = pyqtSignal()
    # History action signals（保留兼容，主入口统一收敛至顶部工具栏与快捷键）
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

    TAB_PROCESS = 0
    TAB_CALIPER = 1
    TAB_QR = 2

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
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 顶层仅保留 3 个高频工作区页签，380px 宽度下完整显示零截断
        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(self._on_tab_changed)

        self.tab_process = self._create_process_tab()
        self.tab_caliper = self._create_caliper_tab()
        self.tab_qr = self._create_qr_tab()

        self.tabs.addTab(self.tab_process, "图像处理")
        self.tabs.addTab(self.tab_caliper, "卡尺测量")
        self.tabs.addTab(self.tab_qr, "二维码")

        main_layout.addWidget(self.tabs, stretch=1)

    def select_tab(self, index: int):
        """切换右侧主工作区页签。"""
        if 0 <= index < self.tabs.count():
            self.tabs.setCurrentIndex(index)

    def set_base_image(self, img: Optional[np.ndarray]):
        """Sets the working image that operations apply onto."""
        self._base_image = img
        self._current_preview_img = None
        self._is_previewing = False
        self._reset_all_sliders_silent()

    def update_history_state(self, can_undo: bool, can_redo: bool, can_reset: bool):
        """历史操作已收敛至主工具栏；保留此方法以维持外部调用兼容。"""
        return

    # -------------------------------------------------------------
    # 1. Image Processing Tab（二级分段切换：基础 / 阈值 / 滤波 / 边缘形态）
    # -------------------------------------------------------------
    def _create_process_tab(self) -> QWidget:
        wrapper = QWidget()
        wrapper.setProperty("tabPage", True)
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # 二级分段导航栏
        seg_row = QHBoxLayout()
        seg_row.setSpacing(4)
        self._proc_sub_group = QButtonGroup(self)
        self._proc_sub_group.setExclusive(True)
        self._proc_sub_buttons = []

        sub_names = ["基础调整", "阈值分割", "滤波平滑", "边缘形态"]
        for idx, name in enumerate(sub_names):
            btn = QPushButton(name)
            btn.setCheckable(True)
            btn.setProperty("segmented", True)
            if idx == 0:
                btn.setChecked(True)
            self._proc_sub_group.addButton(btn, idx)
            self._proc_sub_buttons.append(btn)
            seg_row.addWidget(btn, stretch=1)

        layout.addLayout(seg_row)

        self.proc_stack = QStackedWidget()
        self.proc_stack.setProperty("transparentBg", True)
        self.tab_basic = self._create_basic_page()
        self.tab_threshold = self._create_threshold_page()
        self.tab_filter = self._create_filter_page()
        self.tab_edge_morph = self._create_edge_morph_page()

        self.proc_stack.addWidget(self.tab_basic)
        self.proc_stack.addWidget(self.tab_threshold)
        self.proc_stack.addWidget(self.tab_filter)
        self.proc_stack.addWidget(self.tab_edge_morph)

        self._proc_sub_group.idClicked.connect(self._on_process_sub_changed)
        layout.addWidget(self.proc_stack, stretch=1)
        return wrapper

    def _on_process_sub_changed(self, idx: int):
        if self._is_previewing:
            self._is_previewing = False
            self._current_preview_img = None
            self.cancel_preview_requested.emit()
        self.proc_stack.setCurrentIndex(idx)

    # ---- 1.1 基础调整 ----
    def _create_basic_page(self) -> QWidget:
        widget = QWidget()
        widget.setProperty("transparentBg", True)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # 快捷转换卡片
        quick_card = _make_card()
        ql = QVBoxLayout(quick_card)
        ql.setContentsMargins(10, 8, 10, 10)
        ql.setSpacing(6)
        ql.addWidget(_make_section_label("快捷转换"))

        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(6)
        self.btn_grayscale = QPushButton("转为灰度图")
        self.btn_grayscale.clicked.connect(self._on_apply_grayscale)
        self.btn_invert = QPushButton("颜色反转")
        self.btn_invert.clicked.connect(self._on_apply_invert)
        btn_layout.addWidget(self.btn_grayscale)
        btn_layout.addWidget(self.btn_invert)
        ql.addLayout(btn_layout)
        layout.addWidget(quick_card)

        # 亮度与对比度卡片
        bc_card = _make_card()
        bl = QVBoxLayout(bc_card)
        bl.setContentsMargins(10, 8, 10, 10)
        bl.setSpacing(8)
        bl.addWidget(_make_section_label("亮度与对比度"))

        b_hdr = QHBoxLayout()
        b_hdr.addWidget(QLabel("亮度 (Brightness)"))
        b_hdr.addStretch()
        self.lbl_brightness_val = QLabel("0")
        self.lbl_brightness_val.setStyleSheet("font-family: monospace; color: #60a5fa;")
        b_hdr.addWidget(self.lbl_brightness_val)
        bl.addLayout(b_hdr)

        self.slider_brightness = QSlider(Qt.Orientation.Horizontal)
        self.slider_brightness.setRange(-100, 100)
        self.slider_brightness.setValue(0)
        self.slider_brightness.valueChanged.connect(self._on_bc_slider_changed)
        bl.addWidget(self.slider_brightness)

        c_hdr = QHBoxLayout()
        c_hdr.addWidget(QLabel("对比度 (Contrast)"))
        c_hdr.addStretch()
        self.lbl_contrast_val = QLabel("0")
        self.lbl_contrast_val.setStyleSheet("font-family: monospace; color: #60a5fa;")
        c_hdr.addWidget(self.lbl_contrast_val)
        bl.addLayout(c_hdr)

        self.slider_contrast = QSlider(Qt.Orientation.Horizontal)
        self.slider_contrast.setRange(-100, 100)
        self.slider_contrast.setValue(0)
        self.slider_contrast.valueChanged.connect(self._on_bc_slider_changed)
        bl.addWidget(self.slider_contrast)

        bc_btn_layout = QHBoxLayout()
        bc_btn_layout.setSpacing(6)
        self.btn_apply_bc = QPushButton("应用调节")
        self.btn_apply_bc.setProperty("primary", True)
        self.btn_apply_bc.clicked.connect(self._on_apply_brightness_contrast)
        self.btn_reset_bc = QPushButton("重置")
        self.btn_reset_bc.clicked.connect(self._on_reset_brightness_contrast)
        bc_btn_layout.addWidget(self.btn_apply_bc, stretch=2)
        bc_btn_layout.addWidget(self.btn_reset_bc, stretch=1)
        bl.addLayout(bc_btn_layout)

        layout.addWidget(bc_card)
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

    # ---- 1.2 阈值分割 ----
    def _create_threshold_page(self) -> QWidget:
        widget = QWidget()
        widget.setProperty("transparentBg", True)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        card = _make_card()
        cl = QVBoxLayout(card)
        cl.setContentsMargins(10, 8, 10, 10)
        cl.setSpacing(8)
        cl.addWidget(_make_section_label("二值化参数"))

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("模式"))
        self.cb_thresh_mode = QComboBox()
        self.cb_thresh_mode.addItems(["手动固定阈值 (Binary)", "大津法自适应 (Otsu)"])
        self.cb_thresh_mode.currentIndexChanged.connect(self._on_thresh_params_changed)
        mode_row.addWidget(self.cb_thresh_mode, stretch=1)
        cl.addLayout(mode_row)

        t_hdr = QHBoxLayout()
        self.lbl_thresh_slider_title = QLabel("阈值 (0-255)")
        self.lbl_thresh_val = QLabel("127")
        self.lbl_thresh_val.setStyleSheet("font-family: monospace; color: #60a5fa;")
        t_hdr.addWidget(self.lbl_thresh_slider_title)
        t_hdr.addStretch()
        t_hdr.addWidget(self.lbl_thresh_val)
        cl.addLayout(t_hdr)

        self.slider_thresh = QSlider(Qt.Orientation.Horizontal)
        self.slider_thresh.setRange(0, 255)
        self.slider_thresh.setValue(127)
        self.slider_thresh.valueChanged.connect(self._on_thresh_params_changed)
        cl.addWidget(self.slider_thresh)

        opt_row = QHBoxLayout()
        self.chk_thresh_inv = QCheckBox("反向二值化")
        self.chk_thresh_inv.toggled.connect(self._on_thresh_params_changed)
        self.chk_thresh_preview = QCheckBox("实时预览")
        self.chk_thresh_preview.setChecked(True)
        self.chk_thresh_preview.toggled.connect(self._on_thresh_params_changed)
        opt_row.addWidget(self.chk_thresh_inv)
        opt_row.addStretch()
        opt_row.addWidget(self.chk_thresh_preview)
        cl.addLayout(opt_row)

        self.lbl_otsu_info = QLabel("")
        self.lbl_otsu_info.setStyleSheet("color: #f59e0b; font-weight: 600;")
        self.lbl_otsu_info.setVisible(False)
        cl.addWidget(self.lbl_otsu_info)

        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(6)
        self.btn_apply_thresh = QPushButton("应用二值化")
        self.btn_apply_thresh.setProperty("primary", True)
        self.btn_apply_thresh.clicked.connect(self._on_apply_threshold)
        self.btn_cancel_thresh = QPushButton("取消预览")
        self.btn_cancel_thresh.clicked.connect(self._on_cancel_threshold)
        btn_layout.addWidget(self.btn_apply_thresh, stretch=2)
        btn_layout.addWidget(self.btn_cancel_thresh, stretch=1)
        cl.addLayout(btn_layout)

        layout.addWidget(card)
        layout.addStretch()
        return widget

    def _on_thresh_params_changed(self):
        mode_idx = self.cb_thresh_mode.currentIndex()
        thresh_val = self.slider_thresh.value()
        self.lbl_thresh_val.setText(str(thresh_val))
        inverted = self.chk_thresh_inv.isChecked()

        is_otsu = mode_idx == 1
        self.slider_thresh.setEnabled(not is_otsu)

        if not self.chk_thresh_preview.isChecked():
            self.cancel_preview_requested.emit()
            return

        if self._base_image is None:
            return

        if is_otsu:
            res, computed = ImageProcessor.threshold_otsu(
                self._base_image, inverted=inverted
            )
            self.lbl_otsu_info.setText(f"Otsu 计算阈值: {computed:.1f}")
            self.lbl_otsu_info.setVisible(True)
        else:
            res = ImageProcessor.threshold_binary(
                self._base_image, thresh_val=thresh_val, inverted=inverted
            )
            self.lbl_otsu_info.setText("")
            self.lbl_otsu_info.setVisible(False)

        self._current_preview_img = res
        self._is_previewing = True
        self.preview_requested.emit(res)

    def _on_apply_threshold(self):
        if self._current_preview_img is None:
            self._on_thresh_params_changed()

        if self._current_preview_img is not None:
            mode_name = (
                "Otsu"
                if self.cb_thresh_mode.currentIndex() == 1
                else f"阈值={self.slider_thresh.value()}"
            )
            self.apply_requested.emit(self._current_preview_img, f"二值化 ({mode_name})")
            self._current_preview_img = None
            self._is_previewing = False

    def _on_cancel_threshold(self):
        self._current_preview_img = None
        self._is_previewing = False
        self.cancel_preview_requested.emit()

    # ---- 1.3 滤波平滑 ----
    def _create_filter_page(self) -> QWidget:
        widget = QWidget()
        widget.setProperty("transparentBg", True)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        card = _make_card()
        cl = QVBoxLayout(card)
        cl.setContentsMargins(10, 8, 10, 10)
        cl.setSpacing(8)
        cl.addWidget(_make_section_label("滤波与平滑"))

        type_row = QHBoxLayout()
        type_row.addWidget(QLabel("算法"))
        self.cb_filter_type = QComboBox()
        self.cb_filter_type.addItems(
            ["高斯滤波 (Gaussian)", "均值滤波 (Mean)", "中值滤波 (Median)"]
        )
        self.cb_filter_type.currentIndexChanged.connect(self._on_filter_params_changed)
        type_row.addWidget(self.cb_filter_type, stretch=1)
        cl.addLayout(type_row)

        k_hdr = QHBoxLayout()
        k_hdr.addWidget(QLabel("核大小 (奇数)"))
        k_hdr.addStretch()
        self.lbl_ksize_val = QLabel("5 x 5")
        self.lbl_ksize_val.setStyleSheet("font-family: monospace; color: #60a5fa;")
        k_hdr.addWidget(self.lbl_ksize_val)
        cl.addLayout(k_hdr)

        self.slider_ksize = QSlider(Qt.Orientation.Horizontal)
        self.slider_ksize.setRange(1, 15)
        self.slider_ksize.setValue(2)
        self.ksize_values = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 25, 31, 41, 51]
        self.slider_ksize.valueChanged.connect(self._on_filter_params_changed)
        cl.addWidget(self.slider_ksize)

        s_hdr = QHBoxLayout()
        self.lbl_sigma_title = QLabel("高斯 Sigma (0=自动)")
        self.lbl_sigma_val = QLabel("0.0")
        self.lbl_sigma_val.setStyleSheet("font-family: monospace; color: #60a5fa;")
        s_hdr.addWidget(self.lbl_sigma_title)
        s_hdr.addStretch()
        s_hdr.addWidget(self.lbl_sigma_val)
        cl.addLayout(s_hdr)

        self.slider_sigma = QSlider(Qt.Orientation.Horizontal)
        self.slider_sigma.setRange(0, 100)
        self.slider_sigma.setValue(0)
        self.slider_sigma.valueChanged.connect(self._on_filter_params_changed)
        cl.addWidget(self.slider_sigma)

        self.chk_filter_preview = QCheckBox("实时预览")
        self.chk_filter_preview.setChecked(True)
        self.chk_filter_preview.toggled.connect(self._on_filter_params_changed)
        cl.addWidget(self.chk_filter_preview)

        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(6)
        self.btn_apply_filter = QPushButton("应用滤波")
        self.btn_apply_filter.setProperty("primary", True)
        self.btn_apply_filter.clicked.connect(self._on_apply_filter)
        self.btn_cancel_filter = QPushButton("取消预览")
        self.btn_cancel_filter.clicked.connect(self._on_cancel_filter)
        btn_layout.addWidget(self.btn_apply_filter, stretch=2)
        btn_layout.addWidget(self.btn_cancel_filter, stretch=1)
        cl.addLayout(btn_layout)

        layout.addWidget(card)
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

        is_gaussian = filter_idx == 0
        self.slider_sigma.setEnabled(is_gaussian)
        self.lbl_sigma_title.setEnabled(is_gaussian)
        self.lbl_sigma_val.setEnabled(is_gaussian)

        if not self.chk_filter_preview.isChecked():
            self.cancel_preview_requested.emit()
            return

        if self._base_image is None:
            return

        if filter_idx == 0:
            res = ImageProcessor.gaussian_blur(self._base_image, ksize=ksize, sigma=sigma)
        elif filter_idx == 1:
            res = ImageProcessor.mean_blur(self._base_image, ksize=ksize)
        else:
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

    # ---- 1.4 边缘与形态学 ----
    def _create_edge_morph_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        widget = QWidget()
        widget.setProperty("transparentBg", True)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 2, 0)
        layout.setSpacing(8)

        # 边缘提取卡片
        edge_card = _make_card()
        eg = QVBoxLayout(edge_card)
        eg.setContentsMargins(10, 8, 10, 10)
        eg.setSpacing(6)
        eg.addWidget(_make_section_label("边缘提取"))

        self.cb_edge_type = QComboBox()
        self.cb_edge_type.addItems(["Canny 边缘检测", "Sobel 梯度边缘"])
        self.cb_edge_type.currentIndexChanged.connect(self._on_edge_params_changed)
        eg.addWidget(self.cb_edge_type)

        self.lbl_canny_t1 = QLabel("Canny 低阈值: 50")
        eg.addWidget(self.lbl_canny_t1)
        self.slider_canny_t1 = QSlider(Qt.Orientation.Horizontal)
        self.slider_canny_t1.setRange(0, 255)
        self.slider_canny_t1.setValue(50)
        self.slider_canny_t1.valueChanged.connect(self._on_edge_params_changed)
        eg.addWidget(self.slider_canny_t1)

        self.lbl_canny_t2 = QLabel("Canny 高阈值: 150")
        eg.addWidget(self.lbl_canny_t2)
        self.slider_canny_t2 = QSlider(Qt.Orientation.Horizontal)
        self.slider_canny_t2.setRange(0, 255)
        self.slider_canny_t2.setValue(150)
        self.slider_canny_t2.valueChanged.connect(self._on_edge_params_changed)
        eg.addWidget(self.slider_canny_t2)

        self.cb_sobel_mode = QComboBox()
        self.cb_sobel_mode.addItems(["XY 综合梯度", "X 水平梯度", "Y 垂直梯度"])
        self.cb_sobel_mode.currentIndexChanged.connect(self._on_edge_params_changed)
        self.cb_sobel_mode.setVisible(False)
        eg.addWidget(self.cb_sobel_mode)

        self.btn_apply_edge = QPushButton("应用边缘检测")
        self.btn_apply_edge.setProperty("primary", True)
        self.btn_apply_edge.clicked.connect(self._on_apply_edge)
        eg.addWidget(self.btn_apply_edge)
        layout.addWidget(edge_card)

        # 形态学卡片
        morph_card = _make_card()
        mg = QVBoxLayout(morph_card)
        mg.setContentsMargins(10, 8, 10, 10)
        mg.setSpacing(6)
        mg.addWidget(_make_section_label("形态学操作"))

        self.cb_morph_type = QComboBox()
        self.cb_morph_type.addItems(["膨胀 (Dilate)", "腐蚀 (Erode)"])
        self.cb_morph_type.currentIndexChanged.connect(self._on_morph_params_changed)
        mg.addWidget(self.cb_morph_type)

        morph_grid = QGridLayout()
        morph_grid.setSpacing(6)
        morph_grid.addWidget(QLabel("核大小"), 0, 0)
        self.sp_morph_ksize = QSpinBox()
        self.sp_morph_ksize.setRange(1, 31)
        self.sp_morph_ksize.setSingleStep(2)
        self.sp_morph_ksize.setValue(3)
        self.sp_morph_ksize.valueChanged.connect(self._on_morph_params_changed)
        morph_grid.addWidget(self.sp_morph_ksize, 0, 1)

        morph_grid.addWidget(QLabel("迭代次数"), 0, 2)
        self.sp_morph_iters = QSpinBox()
        self.sp_morph_iters.setRange(1, 10)
        self.sp_morph_iters.setValue(1)
        self.sp_morph_iters.valueChanged.connect(self._on_morph_params_changed)
        morph_grid.addWidget(self.sp_morph_iters, 0, 3)
        mg.addLayout(morph_grid)

        morph_btns = QHBoxLayout()
        morph_btns.setSpacing(6)
        self.btn_apply_morph = QPushButton("应用形态学")
        self.btn_apply_morph.setProperty("primary", True)
        self.btn_apply_morph.clicked.connect(self._on_apply_morph)
        self.btn_cancel_edge_morph = QPushButton("取消预览")
        self.btn_cancel_edge_morph.clicked.connect(self._on_cancel_edge_morph)
        morph_btns.addWidget(self.btn_apply_morph, stretch=2)
        morph_btns.addWidget(self.btn_cancel_edge_morph, stretch=1)
        mg.addLayout(morph_btns)
        layout.addWidget(morph_card)

        layout.addStretch()
        scroll.setWidget(widget)
        return scroll

    def _on_edge_params_changed(self):
        is_canny = self.cb_edge_type.currentIndex() == 0
        self.lbl_canny_t1.setVisible(is_canny)
        self.slider_canny_t1.setVisible(is_canny)
        self.lbl_canny_t2.setVisible(is_canny)
        self.slider_canny_t2.setVisible(is_canny)
        self.cb_sobel_mode.setVisible(not is_canny)

        t1 = self.slider_canny_t1.value()
        t2 = self.slider_canny_t2.value()
        self.lbl_canny_t1.setText(f"Canny 低阈值: {t1}")
        self.lbl_canny_t2.setText(f"Canny 高阈值: {t2}")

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
            op_name = (
                "膨胀 (Dilate)"
                if self.cb_morph_type.currentIndex() == 0
                else "腐蚀 (Erode)"
            )
            self.apply_requested.emit(
                self._current_preview_img, f"{op_name} (核:{self.sp_morph_ksize.value()})"
            )
            self._current_preview_img = None
            self._is_previewing = False

    def _on_cancel_edge_morph(self):
        self._current_preview_img = None
        self._is_previewing = False
        self.cancel_preview_requested.emit()

    # -------------------------------------------------------------
    # 2. Caliper (卡尺测量) Tab — 紧凑双列/三列网格，确保参数/剖面图/结果表同屏展示
    # -------------------------------------------------------------
    def _create_caliper_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        widget = QWidget()
        widget.setProperty("tabPage", True)
        layout = QVBoxLayout(widget)
        layout.setSpacing(6)
        layout.setContentsMargins(8, 8, 8, 8)

        # 顶部单行动作栏：绘制开关 + 当前卡尺标识 + 清除
        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self.chk_caliper_mode = QCheckBox("绘制卡尺 (F7)")
        self.chk_caliper_mode.setToolTip(
            "勾选后左键拖拽画带方向的卡尺线段；Esc 退出，Del 删除选中卡尺"
        )
        self.chk_caliper_mode.toggled.connect(self.caliper_mode_changed.emit)
        action_row.addWidget(self.chk_caliper_mode)

        self.lbl_caliper_current = QLabel("未选中")
        self.lbl_caliper_current.setStyleSheet("color: #60a5fa; font-weight: 600;")
        action_row.addStretch()
        action_row.addWidget(self.lbl_caliper_current)

        self.btn_caliper_clear = QPushButton("清除全部")
        self.btn_caliper_clear.setFixedHeight(26)
        self.btn_caliper_clear.clicked.connect(self.caliper_clear_requested.emit)
        action_row.addWidget(self.btn_caliper_clear)
        layout.addLayout(action_row)

        # 参数卡片（紧凑网格，单边模式仅占约 110px 高度）
        self.caliper_params_group = _make_card()
        pg = QVBoxLayout(self.caliper_params_group)
        pg.setContentsMargins(8, 8, 8, 8)
        pg.setSpacing(6)

        # 行 1：边缘选择 | 极性（双列并排）
        mode_grid = QGridLayout()
        mode_grid.setHorizontalSpacing(6)
        mode_grid.setVerticalSpacing(2)
        mode_grid.addWidget(_make_muted_label("边缘选择"), 0, 0)
        mode_grid.addWidget(_make_muted_label("极性"), 0, 1)

        self.cb_caliper_mode = QComboBox()
        self.cb_caliper_mode.addItems(
            ["首边 (First)", "最强边 (Strongest)", "所有边 (All)", "边缘对 (Pair)"]
        )
        self.cb_caliper_mode.currentIndexChanged.connect(self._on_caliper_params_changed)
        mode_grid.addWidget(self.cb_caliper_mode, 1, 0)

        self.cb_caliper_polarity = QComboBox()
        self.cb_caliper_polarity.addItems(["亮→暗", "暗→亮"])
        self.cb_caliper_polarity.currentIndexChanged.connect(self._on_caliper_params_changed)
        mode_grid.addWidget(self.cb_caliper_polarity, 1, 1)
        mode_grid.setColumnStretch(0, 3)
        mode_grid.setColumnStretch(1, 2)
        pg.addLayout(mode_grid)

        # 行 2：灰度差阈值滑块（单行紧凑）
        th_row = QHBoxLayout()
        th_row.setSpacing(6)
        th_row.addWidget(_make_muted_label("灰度差阈值"))
        self.slider_caliper_threshold = QSlider(Qt.Orientation.Horizontal)
        self.slider_caliper_threshold.setRange(0, 255)
        self.slider_caliper_threshold.setValue(20)
        self.slider_caliper_threshold.setToolTip(
            "直接比较原始条带均值剖面 i-k 与 i+k 的灰度差（0~255），不受平滑压低"
        )
        self.lbl_caliper_threshold_val = QLabel("20")
        self.lbl_caliper_threshold_val.setFixedWidth(26)
        self.lbl_caliper_threshold_val.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.lbl_caliper_threshold_val.setStyleSheet(
            "font-family: monospace; color: #60a5fa; font-weight: 600;"
        )
        th_row.addWidget(self.slider_caliper_threshold, stretch=1)
        th_row.addWidget(self.lbl_caliper_threshold_val)
        pg.addLayout(th_row)
        self.slider_caliper_threshold.valueChanged.connect(self._on_caliper_params_changed)

        # 行 3：投影宽度 | 分区数 | 跨度 k | 平滑窗口（2x2 紧凑网格）
        num_grid = QGridLayout()
        num_grid.setHorizontalSpacing(6)
        num_grid.setVerticalSpacing(2)
        num_grid.addWidget(_make_muted_label("投影宽(px)"), 0, 0)
        num_grid.addWidget(_make_muted_label("分区数"), 0, 1)

        self.sp_caliper_width = QSpinBox()
        self.sp_caliper_width.setRange(1, 500)
        self.sp_caliper_width.setValue(10)
        self.sp_caliper_width.setToolTip("垂直搜索方向的条带投影总宽度（1=单线采样）")
        self.sp_caliper_width.valueChanged.connect(self._on_caliper_width_changed)
        num_grid.addWidget(self.sp_caliper_width, 1, 0)

        self.sp_caliper_sample_count = QSpinBox()
        self.sp_caliper_sample_count.setRange(1, 500)
        self.sp_caliper_sample_count.setValue(1)
        self.sp_caliper_sample_count.setToolTip(
            "将投影宽度沿法向均分为 N 个独立子条带各自找边（1=整体平均，上限不超过投影宽度）"
        )
        self.sp_caliper_sample_count.valueChanged.connect(self._on_caliper_sample_count_changed)
        num_grid.addWidget(self.sp_caliper_sample_count, 1, 1)

        num_grid.addWidget(_make_muted_label("跨度 k"), 2, 0)
        num_grid.addWidget(_make_muted_label("平滑(奇数)"), 2, 1)

        self.sp_caliper_span = QSpinBox()
        self.sp_caliper_span.setRange(1, 10)
        self.sp_caliper_span.setValue(1)
        self.sp_caliper_span.setToolTip("比较原始剖面 i-k 与 i+k 的灰度差")
        self.sp_caliper_span.valueChanged.connect(self._on_caliper_params_changed)
        num_grid.addWidget(self.sp_caliper_span, 3, 0)

        self.sp_caliper_smooth = QSpinBox()
        self.sp_caliper_smooth.setRange(1, 15)
        self.sp_caliper_smooth.setSingleStep(2)
        self.sp_caliper_smooth.setValue(3)
        self.sp_caliper_smooth.setToolTip("沿剖面 1D 高斯核点数（1=不平滑），仅用于峰定位与亚像素")
        self.sp_caliper_smooth.valueChanged.connect(self._on_caliper_smooth_changed)
        num_grid.addWidget(self.sp_caliper_smooth, 3, 1)
        pg.addLayout(num_grid)

        # 边缘对专用参数区（仅边缘对模式展开，紧凑两列排布）
        self.caliper_pair_widget = QWidget()
        self.caliper_pair_widget.setProperty("transparentBg", True)
        pair_layout = QVBoxLayout(self.caliper_pair_widget)
        pair_layout.setContentsMargins(0, 4, 0, 0)
        pair_layout.setSpacing(6)
        pair_layout.addWidget(_make_divider())

        pair_grid = QGridLayout()
        pair_grid.setHorizontalSpacing(6)
        pair_grid.setVerticalSpacing(3)

        pair_grid.addWidget(_make_muted_label("配对类型"), 0, 0)
        pair_grid.addWidget(_make_muted_label("优选策略"), 0, 1)
        self.cb_caliper_pair_type = QComboBox()
        self.cb_caliper_pair_type.addItems(["亮带 (暗→亮→暗)", "暗带 (亮→暗→亮)"])
        self.cb_caliper_pair_type.currentIndexChanged.connect(self._on_caliper_params_changed)
        pair_grid.addWidget(self.cb_caliper_pair_type, 1, 0)

        self.cb_caliper_pair_score = QComboBox()
        self.cb_caliper_pair_score.addItems(["最强对比度", "最接近中心", "最接近目标宽度"])
        self.cb_caliper_pair_score.setToolTip("存在多组候选边缘对时的优选规则")
        self.cb_caliper_pair_score.currentIndexChanged.connect(self._on_caliper_params_changed)
        pair_grid.addWidget(self.cb_caliper_pair_score, 1, 1)

        pair_grid.addWidget(_make_muted_label("最小宽度(px)"), 2, 0)
        pair_grid.addWidget(_make_muted_label("最大宽度(px)"), 2, 1)
        self.sp_caliper_min_width = QSpinBox()
        self.sp_caliper_min_width.setRange(1, 1000)
        self.sp_caliper_min_width.setValue(1)
        self.sp_caliper_min_width.valueChanged.connect(self._on_caliper_min_width_changed)
        pair_grid.addWidget(self.sp_caliper_min_width, 3, 0)

        self.sp_caliper_max_width = QSpinBox()
        self.sp_caliper_max_width.setRange(1, 1000)
        self.sp_caliper_max_width.setValue(50)
        self.sp_caliper_max_width.valueChanged.connect(self._on_caliper_max_width_changed)
        pair_grid.addWidget(self.sp_caliper_max_width, 3, 1)

        pair_grid.addWidget(_make_muted_label("最大中心偏移(0不限)"), 4, 0)
        self.lbl_caliper_target_width = _make_muted_label("目标宽度(px)")
        pair_grid.addWidget(self.lbl_caliper_target_width, 4, 1)

        self.sp_caliper_center_offset = QSpinBox()
        self.sp_caliper_center_offset.setRange(0, 1000)
        self.sp_caliper_center_offset.setValue(0)
        self.sp_caliper_center_offset.setToolTip("配对中心到线段中点的最大像素距离；0=不限")
        self.sp_caliper_center_offset.valueChanged.connect(self._on_caliper_params_changed)
        pair_grid.addWidget(self.sp_caliper_center_offset, 5, 0)

        self.sp_caliper_target_width = QSpinBox()
        self.sp_caliper_target_width.setRange(1, 1000)
        self.sp_caliper_target_width.setValue(20)
        self.sp_caliper_target_width.setToolTip("“最接近目标宽度”优选策略的目标宽度")
        self.sp_caliper_target_width.valueChanged.connect(self._on_caliper_params_changed)
        pair_grid.addWidget(self.sp_caliper_target_width, 5, 1)
        pair_layout.addLayout(pair_grid)

        self.chk_caliper_allow_nested = QCheckBox("允许跨杂边配对")
        self.chk_caliper_allow_nested.setChecked(True)
        self.chk_caliper_allow_nested.setToolTip(
            "勾选后允许跳过带内反光或微纹理杂边配对外边界；取消勾选则仅配对相邻边"
        )
        self.chk_caliper_allow_nested.toggled.connect(self._on_caliper_params_changed)
        pair_layout.addWidget(self.chk_caliper_allow_nested)

        pg.addWidget(self.caliper_pair_widget)
        layout.addWidget(self.caliper_params_group)

        # 测量状态与边缘对汇总
        self.lbl_caliper_status = QLabel("未选中卡尺")
        self.lbl_caliper_status.setWordWrap(True)
        self.lbl_caliper_status.setStyleSheet("color: #f59e0b; font-weight: 600; font-size: 11px;")
        layout.addWidget(self.lbl_caliper_status)

        self.lbl_caliper_pair_info = QLabel("")
        self.lbl_caliper_pair_info.setWordWrap(True)
        self.lbl_caliper_pair_info.setStyleSheet("color: #38bdf8; font-weight: 600; font-size: 11px;")
        self.lbl_caliper_pair_info.setVisible(False)
        layout.addWidget(self.lbl_caliper_pair_info)

        # 边缘明细表
        self.tbl_caliper = QTableWidget(0, 5)
        self.tbl_caliper.setHorizontalHeaderLabels(["#", "X", "Y", "灰度", "灰度差"])
        self.tbl_caliper.setAlternatingRowColors(True)
        self.tbl_caliper.verticalHeader().setVisible(False)
        self.tbl_caliper.verticalHeader().setDefaultSectionSize(22)
        self.tbl_caliper.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_caliper.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_caliper.setMinimumHeight(105)
        header = self.tbl_caliper.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for column in range(1, 5):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.tbl_caliper, stretch=1)

        self._update_caliper_mode_widgets()
        scroll.setWidget(widget)
        return scroll

    def _update_caliper_mode_widgets(self):
        is_pair = self.cb_caliper_mode.currentIndex() == 3
        if hasattr(self, "caliper_pair_widget"):
            self.caliper_pair_widget.setVisible(is_pair)
        if hasattr(self, "cb_caliper_pair_score"):
            use_target = is_pair and self.cb_caliper_pair_score.currentIndex() == 2
            self.lbl_caliper_target_width.setVisible(use_target)
            self.sp_caliper_target_width.setVisible(use_target)
        if hasattr(self, "cb_caliper_polarity"):
            self.cb_caliper_polarity.setEnabled(not is_pair)
            self.cb_caliper_polarity.setToolTip(
                "边缘对模式下方向由配对类型决定" if is_pair else ""
            )

    def _on_caliper_width_changed(self, *args):
        if not self._caliper_params_loading:
            width_v = self.sp_caliper_width.value()
            if self.sp_caliper_sample_count.value() > width_v:
                self.sp_caliper_sample_count.blockSignals(True)
                self.sp_caliper_sample_count.setValue(width_v)
                self.sp_caliper_sample_count.blockSignals(False)
        self._on_caliper_params_changed()

    def _on_caliper_sample_count_changed(self, *args):
        if not self._caliper_params_loading:
            sample_v = self.sp_caliper_sample_count.value()
            if sample_v > self.sp_caliper_width.value():
                self.sp_caliper_width.blockSignals(True)
                self.sp_caliper_width.setValue(sample_v)
                self.sp_caliper_width.blockSignals(False)
        self._on_caliper_params_changed()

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
        score_modes = [
            PAIR_SCORE_STRONGEST,
            PAIR_SCORE_NEAREST_CENTER,
            PAIR_SCORE_TARGET_WIDTH,
        ]
        score_index = min(
            max(self.cb_caliper_pair_score.currentIndex(), 0), len(score_modes) - 1
        )
        return CaliperParams(
            mode=modes[mode_index],
            polarity=polarity,
            threshold=float(self.slider_caliper_threshold.value()),
            smooth=int(self.sp_caliper_smooth.value()),
            width=int(self.sp_caliper_width.value()),
            span=int(self.sp_caliper_span.value()),
            sample_count=int(self.sp_caliper_sample_count.value()),
            pair_type=pair_type,
            min_width=int(self.sp_caliper_min_width.value()),
            max_width=int(self.sp_caliper_max_width.value()),
            max_center_offset=int(self.sp_caliper_center_offset.value()),
            pair_score_mode=score_modes[score_index],
            target_width=float(self.sp_caliper_target_width.value()),
            allow_nested_pairs=bool(self.chk_caliper_allow_nested.isChecked()),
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
            self.sp_caliper_sample_count.setValue(int(getattr(params, "sample_count", 1)))
            self.sp_caliper_span.setValue(int(params.span))
            self.cb_caliper_pair_type.setCurrentIndex(
                1 if params.pair_type == PAIR_DARK_BAND else 0
            )
            self.sp_caliper_min_width.setValue(int(params.min_width))
            self.sp_caliper_max_width.setValue(int(params.max_width))
            self.sp_caliper_center_offset.setValue(int(params.max_center_offset))
            score_map = {
                PAIR_SCORE_STRONGEST: 0,
                PAIR_SCORE_NEAREST_CENTER: 1,
                PAIR_SCORE_TARGET_WIDTH: 2,
            }
            self.cb_caliper_pair_score.setCurrentIndex(
                score_map.get(params.pair_score_mode, 0)
            )
            self.sp_caliper_target_width.setValue(int(round(params.target_width)))
            self.chk_caliper_allow_nested.setChecked(bool(params.allow_nested_pairs))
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
            self.lbl_caliper_current.setText("未选中")
            self.tbl_caliper.setRowCount(0)
            self.lbl_caliper_pair_info.setVisible(False)
            self.lbl_caliper_pair_info.setText("")
            self.lbl_caliper_status.setText("点击“绘制卡尺”或在画布选中卡尺线查看参数与结果")
            return
        self.lbl_caliper_current.setText(f"{label or '卡尺'}（独立参数）")
        if params is not None:
            self._set_caliper_params_widgets(params)
        self.update_caliper_result(result, label)

    def update_caliper_result(self, result, label: str = ""):
        self.tbl_caliper.setRowCount(0)
        self.lbl_caliper_pair_info.setVisible(False)
        self.lbl_caliper_pair_info.setText("")
        if result is None:
            self.lbl_caliper_status.setText(f"{label} 未检测".strip())
            return

        multi_strip = result.sample_count > 1
        for edge in result.selected:
            row = self.tbl_caliper.rowCount()
            self.tbl_caliper.insertRow(row)
            idx_text = (
                f"S{edge.strip_index + 1}-{edge.index}"
                if multi_strip
                else str(edge.index)
            )
            cells = [
                idx_text,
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
        if result.found and multi_strip:
            if result.pairs:
                widths = [p.width for p in result.pairs]
                avg_w = sum(widths) / len(widths)
                self.lbl_caliper_pair_info.setText(
                    f"命中 {result.found_sample_count}/{result.sample_count} 区 | "
                    f"均宽 {avg_w:.2f}px ({min(widths):.2f}~{max(widths):.2f})"
                )
                self.lbl_caliper_pair_info.setVisible(True)
                self.lbl_caliper_status.setText(
                    f"{label} 多分区边缘对 | 命中 {result.found_sample_count}/{result.sample_count} | "
                    f"宽 {result.params.width}px / {result.sample_count}区"
                )
            else:
                self.lbl_caliper_status.setText(
                    f"{label} 分区命中 {result.found_sample_count}/{result.sample_count} | "
                    f"共 {len(result.selected)} 条边 | 宽 {result.params.width}px"
                )
        elif result.found and pair is not None:
            self.lbl_caliper_pair_info.setText(
                f"宽度 {pair.width:.2f}px | 中心 ({pair.center_x:.2f}, "
                f"{pair.center_y:.2f}) | 偏移 {pair.center_offset:.2f}px"
            )
            self.lbl_caliper_pair_info.setVisible(True)
            self.lbl_caliper_status.setText(
                f"{label} 边缘对 | 宽度 {pair.width:.2f}px | "
                f"阈值 {result.params.threshold:g} | 宽 {result.params.width}px | "
                f"k={result.params.span}"
            )
        elif result.found and result.selected:
            first = result.selected[0]
            self.lbl_caliper_status.setText(
                f"{label} 命中 {len(result.selected)}/{len(result.candidates)} | "
                f"({first.x:.2f}, {first.y:.2f}) | 灰度差 {first.contrast:.1f}"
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
            pair_scope = "边缘组合" if result.params.allow_nested_pairs else "相邻边缘"
            return (
                f"未找到边缘对：没有符合配对类型/宽度范围/中心偏移的{pair_scope}"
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
    # 3. QR Code Tab — 紧凑操作栏 + 2x2 解码开关 + 清晰暗色状态与结果表
    # -------------------------------------------------------------
    def _create_qr_tab(self) -> QWidget:
        widget = QWidget()
        widget.setProperty("tabPage", True)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # 顶部主操作行
        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        self.btn_qr_detect = QPushButton("识别二维码 (F5)")
        self.btn_qr_detect.setProperty("primary", True)
        self.btn_qr_detect.clicked.connect(
            lambda: self.qr_detect_requested.emit(self.chk_qr_only_roi.isChecked())
        )
        self.btn_qr_clear = QPushButton("清除标注")
        self.btn_qr_clear.clicked.connect(self.qr_clear_requested.emit)
        top_row.addWidget(self.btn_qr_detect, stretch=2)
        top_row.addWidget(self.btn_qr_clear, stretch=1)
        layout.addLayout(top_row)

        roi_row = QHBoxLayout()
        roi_row.setSpacing(10)
        self.chk_qr_roi_mode = QCheckBox("手动框选 (F6)")
        self.chk_qr_roi_mode.toggled.connect(self.qr_roi_mode_changed.emit)
        self.chk_qr_only_roi = QCheckBox("仅识别框内")
        self.chk_qr_only_roi.setChecked(True)
        self.chk_qr_only_roi.setToolTip("仅识别框选区域；未命中时回退全图避免漏检")
        roi_row.addWidget(self.chk_qr_roi_mode)
        roi_row.addWidget(self.chk_qr_only_roi)
        roi_row.addStretch()
        layout.addLayout(roi_row)

        # 解码参数与提取正则合并为一张紧凑卡片
        cfg_card = _make_card()
        cg = QVBoxLayout(cfg_card)
        cg.setContentsMargins(8, 8, 8, 8)
        cg.setSpacing(6)

        opt_grid = QGridLayout()
        opt_grid.setHorizontalSpacing(8)
        opt_grid.setVerticalSpacing(4)
        self.chk_qr_rotate = QCheckBox("尝试旋转")
        self.chk_qr_rotate.setChecked(True)
        self.chk_qr_downscale = QCheckBox("尝试降采样")
        self.chk_qr_downscale.setChecked(False)
        self.chk_qr_downscale.setToolTip("加速但可能丢失小码，默认关闭")
        self.chk_qr_upscale = QCheckBox("小图放大重试")
        self.chk_qr_upscale.setChecked(True)
        self.chk_qr_qr_only = QCheckBox("仅二维码格式")
        self.chk_qr_qr_only.setChecked(True)

        opt_grid.addWidget(self.chk_qr_rotate, 0, 0)
        opt_grid.addWidget(self.chk_qr_downscale, 0, 1)
        opt_grid.addWidget(self.chk_qr_upscale, 1, 0)
        opt_grid.addWidget(self.chk_qr_qr_only, 1, 1)
        cg.addLayout(opt_grid)

        cg.addWidget(_make_divider())
        regex_row = QHBoxLayout()
        regex_row.setSpacing(6)
        regex_row.addWidget(_make_muted_label("正则提取"))
        self.edt_qr_regex = QLineEdit()
        self.edt_qr_regex.setPlaceholderText(r"可选，如 (\d{8,})，留空用原文")
        self.edt_qr_regex.setToolTip("对解码文本做正则匹配并取第 1 分组")
        regex_row.addWidget(self.edt_qr_regex, stretch=1)
        cg.addLayout(regex_row)
        layout.addWidget(cfg_card)

        # 暗色背景清晰的亮蓝状态提示
        self.lbl_qr_status = QLabel("未识别")
        self.lbl_qr_status.setWordWrap(True)
        self.lbl_qr_status.setStyleSheet("color: #60a5fa; font-weight: 600; font-size: 11px;")
        layout.addWidget(self.lbl_qr_status)

        self.tbl_qr = QTableWidget(0, 3)
        self.tbl_qr.setHorizontalHeaderLabels(["内容", "位置", "耗时"])
        self.tbl_qr.setAlternatingRowColors(True)
        self.tbl_qr.verticalHeader().setVisible(False)
        self.tbl_qr.verticalHeader().setDefaultSectionSize(22)
        self.tbl_qr.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_qr.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tbl_qr.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.tbl_qr.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_qr.itemDoubleClicked.connect(self._on_qr_row_double_clicked)
        layout.addWidget(self.tbl_qr, stretch=1)

        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self.btn_qr_copy = QPushButton("复制结果")
        self.btn_qr_copy.clicked.connect(self._on_qr_copy)
        self.btn_qr_export = QPushButton("导出 CSV")
        self.btn_qr_export.clicked.connect(self._on_qr_export_csv)
        self.btn_qr_diag = QPushButton("诊断")
        self.btn_qr_diag.clicked.connect(self._on_qr_show_diagnostics)
        action_row.addWidget(self.btn_qr_copy)
        action_row.addWidget(self.btn_qr_export)
        action_row.addWidget(self.btn_qr_diag)
        layout.addLayout(action_row)

        self.btn_qr_burn = QPushButton("标注到图像（可撤销）")
        self.btn_qr_burn.setToolTip("把选框与识别文本画进像素并写入历史，可 Ctrl+Z 撤销")
        self.btn_qr_burn.clicked.connect(self.qr_apply_annotation_requested.emit)
        layout.addWidget(self.btn_qr_burn)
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
    """失败诊断窗口：展示每个预处理变体及其命中数量。"""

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
                "color: #4ade80; font-weight: 600;"
                if hits
                else "color: #f87171;"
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
