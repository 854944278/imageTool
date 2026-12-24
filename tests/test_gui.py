"""
Headless tests for MainWindow and GUI components.
"""

import os
import sys
import tempfile
import unittest
import numpy as np

# Ensure offscreen Qt platform before importing Qt
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent

# Create single application instance for tests
app = QApplication.instance()
if app is None:
    app = QApplication([])

# Add project root directory to sys.path
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from gui.main_window import MainWindow
from utils.io_utils import save_image


class TestGUI(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.img_path = os.path.join(self.temp_dir.name, "test_img.png")

        # Generate a test image 200x200
        test_img = np.zeros((200, 200, 3), dtype=np.uint8)
        test_img[:100, :100] = [255, 128, 64]   # custom color
        test_img[100:, 100:] = [100, 150, 200]
        save_image(self.img_path, test_img)

        self.window = MainWindow()
        self.window.load_image_from_path(self.img_path)

    def tearDown(self):
        self.window.close()
        self.temp_dir.cleanup()

    def test_image_loaded_and_properties(self):
        self.assertIsNotNone(self.window.history_mgr.current_image)
        self.assertEqual(self.window.history_mgr.current_image.shape, (200, 200, 3))
        self.assertTrue("200 × 200" in self.window.lbl_status_size.text())

    def test_pixel_hover_updates_hud(self):
        # Directly test hover signal emission
        sample_info = {
            "x": 50,
            "y": 50,
            "width": 200,
            "height": 200,
            "gray": 128,
            "r": 64,
            "g": 128,
            "b": 255,
            "rgb": (64, 128, 255),
            "bgr": (255, 128, 64),
            "hex": "#4080FF",
            "is_gray": False
        }
        self.window.canvas.pixel_hovered.emit(sample_info)

        self.assertEqual(self.window.pixel_hud.lbl_gray_val.text(), "128")
        self.assertIn("50, 50", self.window.pixel_hud.lbl_coords.text())
        self.assertIn("灰度:128", self.window.lbl_status_hover.text())

        # Test hover leave
        self.window.canvas.pixel_left.emit()
        self.assertEqual(self.window.pixel_hud.lbl_gray_val.text(), "--")
        self.assertEqual(self.window.lbl_status_hover.text(), "")

    def test_operations_and_undo_redo(self):
        # Apply grayscale
        self.window.control_panel.btn_grayscale.click()
        curr = self.window.history_mgr.current_image
        self.assertEqual(len(curr.shape), 2)
        self.assertTrue(self.window.history_mgr.can_undo())

        # Apply invert
        self.window.control_panel.btn_invert.click()
        self.assertTrue(self.window.history_mgr.can_undo())

        # Undo invert
        self.window.action_undo()
        self.assertTrue(self.window.history_mgr.can_redo())

        # Redo invert
        self.window.action_redo()
        self.assertFalse(self.window.history_mgr.can_redo())

        # Reset to original
        self.window.action_reset()
        reset_img = self.window.history_mgr.current_image
        self.assertEqual(len(reset_img.shape), 3)

    def test_zoom_fit(self):
        self.window.act_fit.trigger()
        self.window.act_actual.trigger()
        self.assertEqual(self.window.canvas._current_zoom, 1.0)
        self.window.act_zoom_in.trigger()
        self.assertGreater(self.window.canvas._current_zoom, 1.0)

    def test_caliper_independent_params_and_clear(self):
        canvas = self.window.canvas
        panel = self.window.control_panel

        self.window.act_caliper.trigger()
        self.assertTrue(canvas.is_caliper_mode())
        self.assertTrue(panel.chk_caliper_mode.isChecked())

        item1 = canvas.add_caliper(QPointF(10, 50), QPointF(190, 50))
        self.assertIsNotNone(item1)
        self.assertEqual(canvas.caliper_count(), 1)
        self.assertEqual(self.window._active_caliper, item1)
        self.assertEqual(int(item1.params().threshold), 20)
        self.assertEqual(item1.params().mode, "first")
        self.assertEqual(item1.params().polarity, "bright_to_dark")
        self.assertEqual(item1.params().width, 10)
        self.assertEqual(item1.params().span, 1)
        self.assertEqual(panel.sp_caliper_width.value(), 10)
        self.assertEqual(panel.sp_caliper_span.value(), 1)

        # 修改面板参数 -> 只影响当前卡尺 C1
        panel.slider_caliper_threshold.setValue(150)
        panel.sp_caliper_width.setValue(15)
        panel.sp_caliper_span.setValue(2)
        self.assertEqual(int(item1.params().threshold), 150)
        self.assertEqual(item1.params().width, 15)
        self.assertEqual(item1.params().span, 2)
        self.assertIsNotNone(item1.result())
        # 阈值高于该边缘原始灰度差(约 123.35)：未找到边并提示最低可命中阈值
        self.assertFalse(item1.result().found)
        self.assertIn("阈值降到", panel.lbl_caliper_status.text())

        # 极性选反：提示无匹配极性灰度差峰
        panel.cb_caliper_polarity.setCurrentIndex(1)
        self.assertIsNone(item1.result().min_hit_threshold)
        self.assertIn("当前极性无灰度差峰", panel.lbl_caliper_status.text())
        panel.cb_caliper_polarity.setCurrentIndex(0)
        self.assertIn("阈值降到", panel.lbl_caliper_status.text())

        # 新建 C2 继承 C1 参数（含投影宽度、对比跨度）
        item2 = canvas.add_caliper(QPointF(10, 120), QPointF(190, 120))
        self.assertIsNotNone(item2)
        self.assertEqual(canvas.caliper_count(), 2)
        self.assertEqual(item2.label(), "C2")
        self.assertEqual(int(item2.params().threshold), 150)
        self.assertEqual(item2.params().width, 15)
        self.assertEqual(item2.params().span, 2)

        # 修改 C2 参数不应影响 C1
        panel.slider_caliper_threshold.setValue(10)
        panel.sp_caliper_width.setValue(5)
        panel.sp_caliper_span.setValue(3)
        panel.cb_caliper_mode.setCurrentIndex(2)  # 所有边
        panel.cb_caliper_polarity.setCurrentIndex(1)  # 暗到亮
        self.assertEqual(int(item2.params().threshold), 10)
        self.assertEqual(item2.params().width, 5)
        self.assertEqual(item2.params().span, 3)
        self.assertEqual(item2.params().mode, "all")
        self.assertEqual(item2.params().polarity, "dark_to_bright")
        self.assertEqual(int(item1.params().threshold), 150)
        self.assertEqual(item1.params().width, 15)
        self.assertEqual(item1.params().span, 2)
        self.assertEqual(item1.params().mode, "first")
        self.assertEqual(item1.params().polarity, "bright_to_dark")

        # 切换选中卡尺，面板参数跟随
        canvas._scene.clearSelection()
        item1.setSelected(True)
        self.assertEqual(self.window._active_caliper, item1)
        self.assertEqual(panel.slider_caliper_threshold.value(), 150)
        self.assertEqual(panel.sp_caliper_width.value(), 15)
        self.assertEqual(panel.sp_caliper_span.value(), 2)
        self.assertEqual(panel.cb_caliper_mode.currentIndex(), 0)
        self.assertEqual(panel.cb_caliper_polarity.currentIndex(), 0)

        # 删除 C1 后剩余 C2 编号为 C1，参数仍独立保留
        canvas.remove_caliper_item(item1)
        self.assertEqual(canvas.caliper_count(), 1)
        self.assertEqual(item2.label(), "C1")
        self.assertEqual(int(item2.params().threshold), 10)
        self.assertEqual(item2.params().width, 5)
        self.assertEqual(item2.params().span, 3)

        # 清除全部
        self.window._on_caliper_clear()
        self.assertEqual(canvas.caliper_count(), 0)
        self.assertIsNone(self.window._active_caliper)
        self.assertFalse(panel.caliper_params_group.isEnabled())
        self.assertEqual(panel.tbl_caliper.rowCount(), 0)

        # 退出卡尺模式
        self.window.act_caliper.trigger()
        self.assertFalse(canvas.is_caliper_mode())
        self.assertFalse(panel.chk_caliper_mode.isChecked())

    def test_caliper_pair_mode_ui(self):
        band_path = os.path.join(self.temp_dir.name, "band.png")
        band = np.full((200, 200), 50, dtype=np.uint8)
        band[:, 80:120] = 200
        self.assertTrue(save_image(band_path, band))
        self.assertTrue(self.window.load_image_from_path(band_path))

        canvas = self.window.canvas
        panel = self.window.control_panel
        self.window.act_caliper.trigger()
        item = canvas.add_caliper(QPointF(20, 100), QPointF(180, 100))
        self.assertIsNotNone(item)

        # 默认单边模式：配对控件隐藏，极性可用
        self.assertTrue(panel.caliper_pair_widget.isHidden())
        self.assertTrue(panel.cb_caliper_polarity.isEnabled())

        # 切换到边缘对模式
        panel.cb_caliper_mode.setCurrentIndex(3)
        self.assertEqual(item.params().mode, "pair")
        self.assertFalse(panel.caliper_pair_widget.isHidden())
        self.assertFalse(panel.cb_caliper_polarity.isEnabled())
        # 默认阈值 20 应命中亮带
        self.assertTrue(item.result().found)
        pair = item.result().selected_pair
        self.assertIsNotNone(pair)
        self.assertAlmostEqual(pair.width, 40.0, delta=1.5)
        self.assertAlmostEqual(pair.center_x, 99.5, delta=1.0)
        self.assertEqual(panel.tbl_caliper.rowCount(), 2)
        self.assertFalse(panel.lbl_caliper_pair_info.isHidden())
        self.assertIn("宽度", panel.lbl_caliper_pair_info.text())
        self.assertIn("中心", panel.lbl_caliper_pair_info.text())
        self.assertIn("边缘对", panel.lbl_caliper_status.text())

        # 最小宽度过大 -> 未找到边缘对
        panel.sp_caliper_min_width.setValue(60)
        self.assertEqual(item.params().min_width, 60)
        self.assertFalse(item.result().found)
        self.assertEqual(panel.tbl_caliper.rowCount(), 0)
        self.assertTrue(panel.lbl_caliper_pair_info.isHidden())
        self.assertIn("没有符合配对类型", panel.lbl_caliper_status.text())

        # 恢复宽度，调高阈值 -> 未命中提示可命中最低阈值
        panel.sp_caliper_min_width.setValue(1)
        self.assertTrue(item.result().found)
        panel.slider_caliper_threshold.setValue(200)
        self.assertFalse(item.result().found)
        self.assertIsNotNone(item.result().min_hit_threshold)
        self.assertIn("阈值降到", panel.lbl_caliper_status.text())

        # 恢复阈值，配对类型改为暗带 -> 不匹配亮带
        panel.slider_caliper_threshold.setValue(20)
        panel.cb_caliper_pair_type.setCurrentIndex(1)
        self.assertEqual(item.params().pair_type, "dark_band")
        self.assertFalse(item.result().found)
        self.assertNotIn("边缘对", panel.lbl_caliper_pair_info.text())
        self.assertTrue(panel.lbl_caliper_pair_info.isHidden())

        # 切回亮带可重新命中
        panel.cb_caliper_pair_type.setCurrentIndex(0)
        self.assertTrue(item.result().found)

        # 配对优选策略与目标宽度控件联动
        self.assertTrue(panel.sp_caliper_target_width.isHidden())
        panel.cb_caliper_pair_score.setCurrentIndex(2)  # 最接近目标宽度
        self.assertFalse(panel.sp_caliper_target_width.isHidden())
        self.assertEqual(item.params().pair_score_mode, "target_width")
        panel.sp_caliper_target_width.setValue(40)
        self.assertAlmostEqual(item.params().target_width, 40.0)
        panel.chk_caliper_allow_nested.setChecked(False)
        self.assertFalse(item.params().allow_nested_pairs)

    def test_caliper_single_item_recompute_and_min_length(self):
        canvas = self.window.canvas
        self.window.act_caliper.trigger()
        item1 = canvas.add_caliper(QPointF(10, 50), QPointF(180, 50))
        item2 = canvas.add_caliper(QPointF(10, 120), QPointF(180, 120))
        self.assertIsNotNone(item1)
        self.assertIsNotNone(item2)

        # 统计重算目标：仅移动 item2 时不应重算 item1
        recomputed = []
        orig_recompute = self.window._recompute_caliper

        def tracked_recompute(it):
            recomputed.append(it)
            return orig_recompute(it)

        self.window._recompute_caliper = tracked_recompute
        try:
            item2.changed.emit(item2)
        finally:
            self.window._recompute_caliper = orig_recompute
        self.assertEqual(recomputed, [item2])

        # 端点最小长度保护：将终点推到与起点重合，长度仍应 >= MIN_LENGTH(8.0)
        clamped_end = item1._enforce_min_length(item1.start(), item1.start(), item1.end())
        self.assertGreaterEqual(
            ((clamped_end.x() - item1.start().x()) ** 2
             + (clamped_end.y() - item1.start().y()) ** 2) ** 0.5,
            7.99,
        )

    def test_caliper_multi_strip_ui_and_no_profile_widget(self):
        panel = self.window.control_panel
        canvas = self.window.canvas

        # 确认 1D 剖面图控件已移除
        self.assertFalse(hasattr(panel, "caliper_profile"))

        # 构造半幅阶跃图：上半部分有明显竖直边，下半部分为均匀灰度
        partial_path = os.path.join(self.temp_dir.name, "partial_edge.png")
        img = np.full((200, 200), 50, dtype=np.uint8)
        img[60:100, 100:] = 200
        self.assertTrue(save_image(partial_path, img))
        self.assertTrue(self.window.load_image_from_path(partial_path))

        self.window.act_caliper.trigger()
        item = canvas.add_caliper(QPointF(20, 100), QPointF(180, 100))
        self.assertIsNotNone(item)

        # 切换为暗到亮、带宽 80、分区数 4
        panel.cb_caliper_polarity.setCurrentIndex(1)
        panel.sp_caliper_width.setValue(80)
        panel.sp_caliper_sample_count.setValue(4)

        self.assertEqual(item.params().width, 80)
        self.assertEqual(item.params().sample_count, 4)
        res = item.result()
        self.assertIsNotNone(res)
        self.assertEqual(res.sample_count, 4)
        self.assertEqual(res.found_sample_count, 2)
        self.assertTrue(res.found)
        self.assertIn("2/4", panel.lbl_caliper_status.text())
        self.assertEqual(panel.tbl_caliper.rowCount(), 2)
        self.assertTrue(panel.tbl_caliper.item(0, 0).text().startswith("S"))

        # 宽度下调至小于分区数时，分区数应自动同步缩小
        panel.sp_caliper_width.setValue(2)
        self.assertEqual(panel.sp_caliper_sample_count.value(), 2)
        self.assertEqual(item.params().sample_count, 2)

    def test_ui_layout_tabs_and_collapsible_inspector(self):
        panel = self.window.control_panel
        hud = self.window.pixel_hud

        # 顶层 3 个清晰主 Tab
        self.assertEqual(panel.tabs.count(), 3)
        self.assertEqual(panel.tabs.tabText(0), "图像处理")
        self.assertEqual(panel.tabs.tabText(1), "卡尺测量")
        self.assertEqual(panel.tabs.tabText(2), "二维码")

        # 工具栏激活卡尺自动切换到卡尺测量 Tab
        self.window.act_caliper.setChecked(True)
        self.assertEqual(panel.tabs.currentIndex(), panel.TAB_CALIPER)

        # 像素显微镜支持折叠与展开
        self.assertFalse(hud.is_collapsed())
        hud.toggle_collapsed()
        self.assertTrue(hud.is_collapsed())
        self.assertTrue(hud._body.isHidden())
        hud.toggle_collapsed()
        self.assertFalse(hud.is_collapsed())
        self.assertFalse(hud._body.isHidden())


if __name__ == "__main__":
    unittest.main()
