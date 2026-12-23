"""
Pixel Inspector Widget displaying real-time coordinate, grayscale, RGB, and a magnified pixel patch.
"""

from typing import Optional, Dict, Any
import numpy as np
from PyQt6.QtCore import Qt, QRect
from PyQt6.QtGui import QPainter, QColor, QFont, QPen, QBrush, QImage, QPixmap
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QGroupBox,
    QProgressBar,
    QFrame,
)


class MagnifierPatchWidget(QWidget):
    """Draws an NxN magnified pixel patch around the cursor with center crosshair."""

    def __init__(self, patch_size: int = 11, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.patch_size = patch_size  # odd number like 9 or 11
        self._patch_img: Optional[np.ndarray] = None
        self.setFixedSize(140, 140)
        self.setStyleSheet("background-color: #1a1a1c; border: 1px solid #3e3e42; border-radius: 4px;")

    def update_patch(self, img: Optional[np.ndarray], center_x: int, center_y: int):
        if img is None:
            self._patch_img = None
            self.update()
            return

        h, w = img.shape[:2]
        r = self.patch_size // 2
        x0, x1 = center_x - r, center_x + r + 1
        y0, y1 = center_y - r, center_y + r + 1

        # Extract patch with boundary reflection/padding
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
            painter.setPen(QColor(100, 100, 100))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "无信号")
            return

        cell_w = width / self.patch_size
        cell_h = height / self.patch_size
        center_idx = self.patch_size // 2

        is_gray = (len(self._patch_img.shape) == 2)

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

                # Light grid lines
                painter.setPen(QPen(QColor(255, 255, 255, 25)))
                painter.drawRect(rect)

        # Draw red border on center pixel
        cx_rect = QRect(
            int(center_idx * cell_w),
            int(center_idx * cell_h),
            int((center_idx + 1) * cell_w) - int(center_idx * cell_w),
            int((center_idx + 1) * cell_h) - int(center_idx * cell_h),
        )
        painter.setPen(QPen(QColor(255, 50, 50), 2))
        painter.drawRect(cx_rect)


class PixelInspectorWidget(QGroupBox):
    """Sidebar widget showing pixel values, color preview, and magnifier."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__("🔍 像素显微镜 (Pixel Inspector)", parent)

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # Magnifier & Color Swatch container
        top_hbox = QHBoxLayout()
        self.magnifier = MagnifierPatchWidget(patch_size=11, parent=self)
        top_hbox.addWidget(self.magnifier)

        # Right of top: Color Swatch + Hex
        swatch_vbox = QVBoxLayout()
        self.color_swatch = QFrame()
        self.color_swatch.setFixedSize(60, 60)
        self.color_swatch.setStyleSheet(
            "background-color: #2a2a2a; border: 2px solid #555; border-radius: 6px;"
        )
        self.lbl_hex = QLabel("#------")
        self.lbl_hex.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_hex.setStyleSheet("font-family: monospace; font-weight: bold; color: #bbb;")

        swatch_vbox.addWidget(self.color_swatch, alignment=Qt.AlignmentFlag.AlignCenter)
        swatch_vbox.addWidget(self.lbl_hex)
        top_hbox.addLayout(swatch_vbox)

        layout.addLayout(top_hbox)

        # Coordinates
        self.lbl_coords = QLabel("坐标 (X, Y): -- , --")
        self.lbl_coords.setStyleSheet("font-size: 13px; font-weight: bold; color: #4db8ff;")
        layout.addWidget(self.lbl_coords)

        # Gray Value Highlight
        gray_header_layout = QHBoxLayout()
        lbl_gray_title = QLabel("灰度 (Gray):")
        lbl_gray_title.setStyleSheet("font-weight: bold;")
        self.lbl_gray_val = QLabel("--")
        self.lbl_gray_val.setStyleSheet(
            "font-size: 16px; font-weight: bold; color: #ffca28; font-family: monospace;"
        )
        gray_header_layout.addWidget(lbl_gray_title)
        gray_header_layout.addStretch()
        gray_header_layout.addWidget(self.lbl_gray_val)
        layout.addLayout(gray_header_layout)

        # Gray intensity visual bar
        self.bar_gray = QProgressBar()
        self.bar_gray.setRange(0, 255)
        self.bar_gray.setValue(0)
        self.bar_gray.setTextVisible(False)
        self.bar_gray.setFixedHeight(8)
        self.bar_gray.setStyleSheet("""
            QProgressBar {
                background-color: #222;
                border: 1px solid #444;
                border-radius: 4px;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #111, stop:1 #fff);
                border-radius: 3px;
            }
        """)
        layout.addWidget(self.bar_gray)

        # RGB breakdown
        self.lbl_rgb = QLabel("RGB: ( -- , -- , -- )")
        self.lbl_rgb.setStyleSheet("font-family: monospace; font-size: 12px; color: #ccc;")
        layout.addWidget(self.lbl_rgb)

    def update_pixel(self, info: Optional[Dict[str, Any]], img: Optional[np.ndarray]):
        """Update display with current hovered pixel info."""
        if info is None or img is None:
            self.clear()
            return

        x, y = info["x"], info["y"]
        gray = info["gray"]
        r, g, b = info["rgb"]
        hex_code = info["hex"]

        self.lbl_coords.setText(f"坐标 (X, Y): {x}, {y}")
        self.lbl_gray_val.setText(f"{gray}")
        self.bar_gray.setValue(gray)

        if info["is_gray"]:
            self.lbl_rgb.setText(f"单通道灰度值: {gray}")
        else:
            self.lbl_rgb.setText(f"R:{r:3d}  G:{g:3d}  B:{b:3d}")

        self.lbl_hex.setText(hex_code)
        self.color_swatch.setStyleSheet(
            f"background-color: {hex_code}; border: 2px solid #888; border-radius: 6px;"
        )

        self.magnifier.update_patch(img, x, y)

    def clear(self):
        """Reset inspector to idle state."""
        self.lbl_coords.setText("坐标 (X, Y): -- , --")
        self.lbl_gray_val.setText("--")
        self.bar_gray.setValue(0)
        self.lbl_rgb.setText("RGB: ( -- , -- , -- )")
        self.lbl_hex.setText("#------")
        self.color_swatch.setStyleSheet(
            "background-color: #2a2a2a; border: 2px solid #555; border-radius: 6px;"
        )
        self.magnifier.clear()
