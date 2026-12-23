"""
Pixel Inspector Widget displaying real-time coordinate, grayscale, RGB, and a magnified pixel patch.
Supports compact horizontal layout and one-click collapse to free vertical space.
"""

from typing import Optional, Dict, Any
import numpy as np
from PyQt6.QtCore import Qt, QRect
from PyQt6.QtGui import QPainter, QColor, QPen
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QFrame,
    QPushButton,
)


class MagnifierPatchWidget(QWidget):
    """Draws an NxN magnified pixel patch around the cursor with center crosshair."""

    def __init__(self, patch_size: int = 11, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.patch_size = patch_size  # odd number like 9 or 11
        self._patch_img: Optional[np.ndarray] = None
        self.setFixedSize(96, 96)
        self.setStyleSheet(
            "background-color: #16181d; border: 1px solid #353a46; border-radius: 4px;"
        )

    def update_patch(self, img: Optional[np.ndarray], center_x: int, center_y: int):
        if img is None:
            self._patch_img = None
            self.update()
            return

        h, w = img.shape[:2]
        r = self.patch_size // 2
        x0, x1 = center_x - r, center_x + r + 1
        y0, y1 = center_y - r, center_y + r + 1

        pad_top = max(0, -y0)
        pad_bottom = max(0, y1 - h)
        pad_left = max(0, -x0)
        pad_right = max(0, x1 - w)

        crop_y0 = max(0, y0)
        crop_y1 = min(h, y1)
        crop_x0 = max(0, x0)
        crop_x1 = min(w, x1)

        crop = img[crop_y0:crop_y1, crop_x0:crop_x1]
        if crop.size == 0:
            self._patch_img = None
            self.update()
            return

        if len(img.shape) == 2:
            pad_spec = ((pad_top, pad_bottom), (pad_left, pad_right))
        else:
            pad_spec = ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0))

        if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
            self._patch_img = np.pad(crop, pad_spec, mode="edge")
        else:
            self._patch_img = crop.copy()

        self.update()

    def clear(self):
        self._patch_img = None
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        width = self.width()
        height = self.height()

        if self._patch_img is None:
            painter.setPen(QColor(115, 122, 138))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "无信号")
            return

        cell_w = width / self.patch_size
        cell_h = height / self.patch_size
        center_idx = self.patch_size // 2

        is_gray = len(self._patch_img.shape) == 2

        for py in range(self.patch_size):
            for px in range(self.patch_size):
                if py >= self._patch_img.shape[0] or px >= self._patch_img.shape[1]:
                    continue
                if is_gray:
                    val = int(self._patch_img[py, px])
                    color = QColor(val, val, val)
                else:
                    b, g, r = [int(v) for v in self._patch_img[py, px, :3]]
                    color = QColor(r, g, b)

                rect = QRect(
                    int(px * cell_w),
                    int(py * cell_h),
                    int((px + 1) * cell_w) - int(px * cell_w),
                    int((py + 1) * cell_h) - int(py * cell_h),
                )
                painter.fillRect(rect, color)

                painter.setPen(QPen(QColor(255, 255, 255, 24)))
                painter.drawRect(rect)

        cx_rect = QRect(
            int(center_idx * cell_w),
            int(center_idx * cell_h),
            int((center_idx + 1) * cell_w) - int(center_idx * cell_w),
            int((center_idx + 1) * cell_h) - int(center_idx * cell_h),
        )
        painter.setPen(QPen(QColor(255, 72, 72), 2))
        painter.drawRect(cx_rect)


class PixelInspectorWidget(QFrame):
    """紧凑可折叠像素显微镜卡片，收起后仍在标题栏保留实时坐标与灰度摘要。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setProperty("card", True)
        self._collapsed = False

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 6, 10, 8)
        root.setSpacing(6)

        # 顶部标题行：标题 + 折叠态实时摘要 + 收起/展开按钮
        header = QHBoxLayout()
        header.setSpacing(6)
        title = QLabel("像素显微镜")
        title.setProperty("sectionTitle", True)
        header.addWidget(title)

        self.lbl_compact_summary = QLabel("悬停图像查看像素")
        self.lbl_compact_summary.setProperty("muted", True)
        self.lbl_compact_summary.setStyleSheet(
            "font-family: monospace; font-size: 11px; color: #9aa3b2;"
        )
        header.addWidget(self.lbl_compact_summary, stretch=1)

        self.btn_toggle = QPushButton("收起")
        self.btn_toggle.setProperty("ghost", True)
        self.btn_toggle.setFixedHeight(22)
        self.btn_toggle.clicked.connect(self.toggle_collapsed)
        header.addWidget(self.btn_toggle)
        root.addLayout(header)

        # 可折叠内容区：左侧 96x96 放大镜 + 右侧紧凑数据栈
        self._body = QWidget()
        self._body.setProperty("transparentBg", True)
        body_layout = QHBoxLayout(self._body)
        body_layout.setContentsMargins(0, 2, 0, 0)
        body_layout.setSpacing(10)

        self.magnifier = MagnifierPatchWidget(patch_size=11, parent=self._body)
        body_layout.addWidget(self.magnifier, alignment=Qt.AlignmentFlag.AlignTop)

        info_col = QVBoxLayout()
        info_col.setContentsMargins(0, 0, 0, 0)
        info_col.setSpacing(5)

        # 第 1 行：色块 + Hex + 灰度值高亮
        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        self.color_swatch = QFrame()
        self.color_swatch.setFixedSize(22, 22)
        self.color_swatch.setStyleSheet(
            "background-color: #2a2d34; border: 1px solid #555c6e; border-radius: 4px;"
        )
        self.lbl_hex = QLabel("#------")
        self.lbl_hex.setStyleSheet(
            "font-family: monospace; font-size: 12px; color: #b8c1d1;"
        )
        lbl_gray_tag = QLabel("灰")
        lbl_gray_tag.setStyleSheet("color: #8f98a8; font-size: 11px;")
        self.lbl_gray_val = QLabel("--")
        self.lbl_gray_val.setStyleSheet(
            "font-size: 16px; font-weight: bold; color: #f59e0b; font-family: monospace;"
        )
        top_row.addWidget(self.color_swatch)
        top_row.addWidget(self.lbl_hex)
        top_row.addStretch()
        top_row.addWidget(lbl_gray_tag)
        top_row.addWidget(self.lbl_gray_val)
        info_col.addLayout(top_row)

        # 第 2 行：灰度强弱条
        self.bar_gray = QProgressBar()
        self.bar_gray.setRange(0, 255)
        self.bar_gray.setValue(0)
        self.bar_gray.setTextVisible(False)
        self.bar_gray.setFixedHeight(6)
        self.bar_gray.setStyleSheet("""
            QProgressBar {
                background-color: #181a1f;
                border: 1px solid #323744;
                border-radius: 3px;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #222, stop:1 #f8fafc);
                border-radius: 2px;
            }
        """)
        info_col.addWidget(self.bar_gray)

        # 第 3 行：坐标
        self.lbl_coords = QLabel("坐标: --, --")
        self.lbl_coords.setStyleSheet(
            "font-size: 12px; font-weight: 600; color: #60a5fa; font-family: monospace;"
        )
        info_col.addWidget(self.lbl_coords)

        # 第 4 行：RGB / 单通道灰度
        self.lbl_rgb = QLabel("RGB: ( --, --, -- )")
        self.lbl_rgb.setStyleSheet(
            "font-family: monospace; font-size: 11px; color: #b8c1d1;"
        )
        info_col.addWidget(self.lbl_rgb)
        info_col.addStretch()

        body_layout.addLayout(info_col, stretch=1)
        root.addWidget(self._body)
        self._summary_text = "悬停图像查看像素"
        self.lbl_compact_summary.setText("")

    def set_collapsed(self, collapsed: bool):
        self._collapsed = bool(collapsed)
        self._body.setVisible(not self._collapsed)
        self.lbl_compact_summary.setText(self._summary_text if self._collapsed else "")
        self.btn_toggle.setText("展开" if self._collapsed else "收起")

    def is_collapsed(self) -> bool:
        return self._collapsed

    def toggle_collapsed(self):
        self.set_collapsed(not self._collapsed)

    def update_pixel(self, info: Optional[Dict[str, Any]], img: Optional[np.ndarray]):
        """Update display with current hovered pixel info."""
        if info is None or img is None:
            self.clear()
            return

        x, y = info["x"], info["y"]
        gray = info["gray"]
        r, g, b = info["rgb"]
        hex_code = info["hex"]

        self.lbl_coords.setText(f"坐标: {x}, {y}")
        self.lbl_gray_val.setText(f"{gray}")
        self.bar_gray.setValue(gray)
        self._summary_text = f"({x}, {y})  灰:{gray}"
        if self._collapsed:
            self.lbl_compact_summary.setText(self._summary_text)

        if info["is_gray"]:
            self.lbl_rgb.setText(f"灰度通道: {gray}")
        else:
            self.lbl_rgb.setText(f"R:{r:3d}  G:{g:3d}  B:{b:3d}")

        self.lbl_hex.setText(hex_code)
        self.color_swatch.setStyleSheet(
            f"background-color: {hex_code}; border: 1px solid #8a94a8; border-radius: 4px;"
        )

        self.magnifier.update_patch(img, x, y)

    def clear(self):
        """Reset inspector to idle state."""
        self.lbl_coords.setText("坐标: --, --")
        self.lbl_gray_val.setText("--")
        self.bar_gray.setValue(0)
        self.lbl_rgb.setText("RGB: ( --, --, -- )")
        self.lbl_hex.setText("#------")
        self._summary_text = "悬停图像查看像素"
        if self._collapsed:
            self.lbl_compact_summary.setText(self._summary_text)
        self.color_swatch.setStyleSheet(
            "background-color: #2a2d34; border: 1px solid #555c6e; border-radius: 4px;"
        )
        self.magnifier.clear()
