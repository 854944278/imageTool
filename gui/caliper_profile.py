"""1D 卡尺剖面曲线控件：灰度曲线 + 原始灰度差(i±k)曲线 + 阈值线 + 边缘标记。"""

from typing import Optional

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget

try:
    from core.caliper import CaliperResult
except (ImportError, ValueError):
    from ..core.caliper import CaliperResult


class CaliperProfileWidget(QWidget):
    """绘制卡尺的灰度剖面与原始灰度差剖面。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._result: Optional[CaliperResult] = None
        self.setMinimumHeight(170)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )

    def set_result(self, result: Optional[CaliperResult]):
        self._result = result
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect()
        painter.fillRect(rect, QColor(24, 26, 31))
        border_pen = QPen(QColor(50, 55, 68), 1.0)
        painter.setPen(border_pen)
        painter.drawRect(rect.adjusted(0, 0, -1, -1))

        font = QFont("Consolas")
        font.setPixelSize(10)
        painter.setFont(font)

        result = self._result
        if (
            result is None
            or result.positions.size < 2
            or result.length <= 1e-6
            or result.samples.size < 2
        ):
            painter.setPen(QPen(QColor(140, 140, 150)))
            painter.drawText(
                rect, Qt.AlignmentFlag.AlignCenter, "无卡尺剖面数据"
            )
            return

        left, right, top, bottom = 32.0, 10.0, 22.0, 18.0
        plot_w = max(10.0, rect.width() - left - right)
        plot_h = max(10.0, rect.height() - top - bottom)
        x0, y0 = left, top
        x1, y1 = left + plot_w, top + plot_h

        positions = result.positions.astype(np.float64)
        samples = result.samples.astype(np.float64)
        smoothed = result.smoothed.astype(np.float64)
        length = float(result.length)
        span = max(1, int(result.params.span))

        # 带符号原始灰度差：diff[i] = samples[i+k] - samples[i-k]
        diff = np.full(samples.size, np.nan, dtype=np.float64)
        diff_start = span
        diff_end = samples.size - 1 - span
        if diff_end >= diff_start:
            idx = np.arange(diff_start, diff_end + 1)
            diff[diff_start : diff_end + 1] = (
                samples[idx + span] - samples[idx - span]
            )
        valid_diff = diff[~np.isnan(diff)]

        def map_x(t: float) -> float:
            return x0 + (float(t) / length) * plot_w

        def map_gray(v: float) -> float:
            v = min(255.0, max(0.0, float(v)))
            return y0 + (1.0 - v / 255.0) * plot_h

        max_abs_diff = (
            float(np.max(np.abs(valid_diff))) if valid_diff.size else 0.0
        )
        threshold = float(result.params.threshold)
        d_scale = max(threshold, max_abs_diff, 1.0) * 1.15

        def map_diff(v: float) -> float:
            ratio = (float(v) + d_scale) / (2.0 * d_scale)
            ratio = min(1.0, max(0.0, ratio))
            return y0 + (1.0 - ratio) * plot_h

        # 水平网格：灰度 0 / 128 / 255
        grid_pen = QPen(QColor(255, 255, 255, 22), 1.0)
        painter.setPen(grid_pen)
        for level in (0.0, 128.0, 255.0):
            gy = map_gray(level)
            painter.drawLine(QPointF(x0, gy), QPointF(x1, gy))

        # 灰度差零线
        zero_y = map_diff(0.0)
        zero_pen = QPen(QColor(255, 255, 255, 55), 1.0)
        zero_pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(zero_pen)
        painter.drawLine(QPointF(x0, zero_y), QPointF(x1, zero_y))

        # 阈值线（+θ / -θ，与原始灰度差曲线同一坐标）
        if threshold > 0.0:
            th_pen = QPen(QColor(255, 213, 79, 130), 1.0)
            th_pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(th_pen)
            painter.drawLine(
                QPointF(x0, map_diff(threshold)),
                QPointF(x1, map_diff(threshold)),
            )
            painter.drawLine(
                QPointF(x0, map_diff(-threshold)),
                QPointF(x1, map_diff(-threshold)),
            )

        # 边缘对：高亮两边缘之间的宽度区间
        pair = result.selected_pair
        if pair is not None:
            xa = map_x(min(pair.edge1.t, pair.edge2.t))
            xb = map_x(max(pair.edge1.t, pair.edge2.t))
            painter.fillRect(
                QRectF(xa, y0, max(1.0, xb - xa), plot_h),
                QColor(255, 78, 78, 26),
            )

        # 候选边竖线（选中边高亮）
        selected_ts = [edge.t for edge in result.selected]
        for edge in result.candidates:
            is_selected = any(abs(edge.t - st) < 1e-6 for st in selected_ts)
            if is_selected:
                pen = QPen(QColor(255, 78, 78, 220), 1.2)
            else:
                pen = QPen(QColor(255, 235, 120, 60), 1.0)
                pen.setStyle(Qt.PenStyle.DotLine)
            painter.setPen(pen)
            ex = map_x(edge.t)
            painter.drawLine(QPointF(ex, y0), QPointF(ex, y1))
            if is_selected:
                painter.setBrush(QColor(255, 78, 78))
                painter.drawEllipse(QPointF(ex, map_diff(edge.contrast)), 3.0, 3.0)
                painter.setBrush(Qt.BrushStyle.NoBrush)

        # 灰度曲线（浅蓝；原始略淡，平滑后实线）
        raw_poly = QPolygonF(
            [
                QPointF(map_x(positions[i]), map_gray(samples[i]))
                for i in range(samples.size)
            ]
        )
        raw_pen = QPen(QColor(77, 184, 255, 90), 1.0)
        painter.setPen(raw_pen)
        painter.drawPolyline(raw_poly)

        gray_poly = QPolygonF(
            [
                QPointF(map_x(positions[i]), map_gray(smoothed[i]))
                for i in range(smoothed.size)
            ]
        )
        gray_pen = QPen(QColor(77, 184, 255), 1.5)
        painter.setPen(gray_pen)
        painter.drawPolyline(gray_poly)

        # 原始灰度差曲线（橙色，仅绘制有效索引区间）
        if valid_diff.size >= 2:
            diff_poly = QPolygonF(
                [
                    QPointF(map_x(positions[i]), map_diff(diff[i]))
                    for i in range(diff_start, diff_end + 1)
                ]
            )
            diff_pen = QPen(QColor(255, 183, 77), 1.5)
            painter.setPen(diff_pen)
            painter.drawPolyline(diff_poly)

        # 图例与坐标标注
        painter.setPen(QPen(QColor(77, 184, 255)))
        painter.drawText(QPointF(x0, 14.0), "灰")
        painter.setPen(QPen(QColor(255, 183, 77)))
        painter.drawText(QPointF(x0 + 18.0, 14.0), f"差k={span}")
        painter.setPen(QPen(QColor(200, 200, 205)))
        painter.drawText(
            QPointF(x0 + 66.0, 14.0),
            f"阈值={threshold:g} 宽={result.params.width} k={span}",
        )

        painter.setPen(QPen(QColor(150, 150, 160)))
        painter.drawText(QPointF(4.0, y0 + 8.0), "255")
        painter.drawText(QPointF(14.0, y1), "0")
        painter.drawText(QPointF(x0, y1 + 14.0), "0")
        end_text = f"{length:.0f}px"
        painter.drawText(
            QPointF(x1 - painter.fontMetrics().horizontalAdvance(end_text), y1 + 14.0),
            end_text,
        )
        diff_text = f"±{d_scale:.0f}"
        painter.drawText(
            QPointF(
                x1 - painter.fontMetrics().horizontalAdvance(diff_text),
                14.0,
            ),
            diff_text,
        )
        painter.end()
