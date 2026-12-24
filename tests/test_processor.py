"""
Unit tests for core image processor, history manager, and I/O utilities.
"""

import os
import tempfile
import unittest
import numpy as np

import sys
from pathlib import Path

# Add project root directory to sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from core.image_processor import ImageProcessor
from algo.caliper import (
    CaliperParams,
    MODE_ALL,
    MODE_FIRST,
    MODE_PAIR,
    MODE_STRONGEST,
    PAIR_BRIGHT_BAND,
    PAIR_DARK_BAND,
    PAIR_SCORE_NEAREST_CENTER,
    PAIR_SCORE_STRONGEST,
    PAIR_SCORE_TARGET_WIDTH,
    POLARITY_BRIGHT_TO_DARK,
    POLARITY_DARK_TO_BRIGHT,
    detect_caliper_edges,
)
from core.history_manager import HistoryManager
from utils.io_utils import read_image, save_image, get_pixel_info, cv_to_qimage


class TestImageProcessor(unittest.TestCase):
    def setUp(self):
        # Create a synthetic 100x100 BGR image
        self.bgr_img = np.zeros((100, 100, 3), dtype=np.uint8)
        self.bgr_img[:50, :50] = [255, 0, 0]    # Blue top-left
        self.bgr_img[:50, 50:] = [0, 255, 0]    # Green top-right
        self.bgr_img[50:, :50] = [0, 0, 255]    # Red bottom-left
        self.bgr_img[50:, 50:] = [200, 200, 200]  # Light gray bottom-right

        # Grayscale image
        self.gray_img = ImageProcessor.to_grayscale(self.bgr_img)

    def test_grayscale_conversion(self):
        gray = ImageProcessor.to_grayscale(self.bgr_img)
        self.assertEqual(len(gray.shape), 2)
        self.assertEqual(gray.shape, (100, 100))

        # Idempotent for already grayscale
        gray2 = ImageProcessor.to_grayscale(gray)
        self.assertEqual(gray2.shape, (100, 100))

    def test_brightness_contrast(self):
        adj = ImageProcessor.adjust_brightness_contrast(self.bgr_img, brightness=30, contrast=20)
        self.assertEqual(adj.shape, self.bgr_img.shape)
        self.assertEqual(adj.dtype, np.uint8)

    def test_invert(self):
        inverted = ImageProcessor.invert_colors(self.gray_img)
        self.assertEqual(inverted.shape, self.gray_img.shape)
        # Check an arbitrary pixel: 255 - orig
        self.assertEqual(int(inverted[0, 0]), 255 - int(self.gray_img[0, 0]))

    def test_threshold(self):
        bin_img = ImageProcessor.threshold_binary(self.gray_img, thresh_val=100, inverted=False)
        self.assertEqual(bin_img.shape, (100, 100))
        unique_vals = set(np.unique(bin_img))
        self.assertTrue(unique_vals.issubset({0, 255}))

        otsu_img, val = ImageProcessor.threshold_otsu(self.gray_img)
        self.assertEqual(otsu_img.shape, (100, 100))
        self.assertGreaterEqual(val, 0)

    def test_filters(self):
        g_blur = ImageProcessor.gaussian_blur(self.bgr_img, ksize=5)
        self.assertEqual(g_blur.shape, self.bgr_img.shape)

        m_blur = ImageProcessor.mean_blur(self.bgr_img, ksize=5)
        self.assertEqual(m_blur.shape, self.bgr_img.shape)

        med_blur = ImageProcessor.median_blur(self.bgr_img, ksize=5)
        self.assertEqual(med_blur.shape, self.bgr_img.shape)

    def test_edges_and_morphology(self):
        canny = ImageProcessor.canny_edge(self.gray_img, threshold1=50, threshold2=150)
        self.assertEqual(canny.shape, (100, 100))

        sobel = ImageProcessor.sobel_edge(self.gray_img, mode="both")
        self.assertEqual(sobel.shape, (100, 100))

        dilate = ImageProcessor.morphology_operation(canny, op_type="dilate", ksize=3)
        self.assertEqual(dilate.shape, (100, 100))

        erode = ImageProcessor.morphology_operation(canny, op_type="erode", ksize=3)
        self.assertEqual(erode.shape, (100, 100))


class TestCaliper(unittest.TestCase):
    def _step_image(self):
        # 左暗 50 / 右亮 200，竖直边位于 x=49 与 x=50 之间
        img = np.full((100, 100), 50, dtype=np.uint8)
        img[:, 50:] = 200
        return img

    def _multi_edge_image(self):
        # 水平方向多台阶：下降沿(19/20, -100)、上升沿(39/40, +50)、
        # 下降沿(59/60, -150)、上升沿(79/80, +100)
        img = np.zeros((100, 100), dtype=np.uint8)
        img[:, 0:20] = 200
        img[:, 20:40] = 100
        img[:, 40:60] = 150
        img[:, 60:80] = 0
        img[:, 80:100] = 100
        return img

    def test_step_edge_direction_and_subpixel(self):
        img = self._step_image()
        # 暗到亮：沿 +x 灰度上升
        res = detect_caliper_edges(
            img,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_FIRST,
                polarity=POLARITY_DARK_TO_BRIGHT,
                threshold=20.0,
                smooth=3,
            ),
        )
        self.assertTrue(res.found)
        self.assertEqual(len(res.selected), 1)
        edge = res.selected[0]
        self.assertAlmostEqual(edge.x, 49.5, delta=0.6)
        self.assertAlmostEqual(edge.y, 50.0, delta=1e-3)
        self.assertGreater(edge.gradient, 0.0)
        self.assertGreater(edge.strength, 50.0)
        # 原始灰度差：阶跃 50 -> 200，i±1 两点灰度差为 150
        self.assertAlmostEqual(edge.contrast, 150.0, delta=1.0)
        # 剖面数组长度一致
        self.assertEqual(res.positions.size, res.samples.size)
        self.assertEqual(res.positions.size, res.smoothed.size)
        self.assertEqual(res.positions.size, res.gradient.size)
        self.assertEqual(res.positions.size, 81)

        # 同一图按亮到暗：无下降沿
        res_rev = detect_caliper_edges(
            img,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_FIRST,
                polarity=POLARITY_BRIGHT_TO_DARK,
                threshold=20.0,
                smooth=3,
            ),
        )
        self.assertFalse(res_rev.found)
        self.assertEqual(res_rev.selected, [])
        self.assertIsNone(res_rev.min_hit_threshold)

        # 阈值高于原始灰度差 (150)：无结果
        res_high = detect_caliper_edges(
            img,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_FIRST,
                polarity=POLARITY_DARK_TO_BRIGHT,
                threshold=160.0,
                smooth=1,
            ),
        )
        self.assertFalse(res_high.found)
        self.assertAlmostEqual(res_high.min_hit_threshold, 150.0, delta=1.0)

    def test_first_strongest_all_modes(self):
        img = self._multi_edge_image()
        # 亮到暗：x≈19.5 (强度约50) 与 x≈59.5 (强度约75)
        first = detect_caliper_edges(
            img,
            (5, 50),
            (95, 50),
            CaliperParams(
                mode=MODE_FIRST,
                polarity=POLARITY_BRIGHT_TO_DARK,
                threshold=20.0,
                smooth=1,
            ),
        )
        self.assertTrue(first.found)
        self.assertEqual(len(first.candidates), 2)
        self.assertAlmostEqual(first.selected[0].x, 19.5, delta=0.6)

        strongest = detect_caliper_edges(
            img,
            (5, 50),
            (95, 50),
            CaliperParams(
                mode=MODE_STRONGEST,
                polarity=POLARITY_BRIGHT_TO_DARK,
                threshold=20.0,
                smooth=1,
            ),
        )
        self.assertEqual(len(strongest.selected), 1)
        self.assertAlmostEqual(strongest.selected[0].x, 59.5, delta=0.6)

        all_edges = detect_caliper_edges(
            img,
            (5, 50),
            (95, 50),
            CaliperParams(
                mode=MODE_ALL,
                polarity=POLARITY_BRIGHT_TO_DARK,
                threshold=20.0,
                smooth=1,
            ),
        )
        self.assertEqual(len(all_edges.selected), 2)
        xs = [e.x for e in all_edges.selected]
        self.assertLess(xs[0], xs[1])
        self.assertAlmostEqual(xs[0], 19.5, delta=0.6)
        self.assertAlmostEqual(xs[1], 59.5, delta=0.6)

        # 暗到亮：x≈39.5 (强度约25) 与 x≈79.5 (强度约50)，最强为 79.5
        rising = detect_caliper_edges(
            img,
            (5, 50),
            (95, 50),
            CaliperParams(
                mode=MODE_STRONGEST,
                polarity=POLARITY_DARK_TO_BRIGHT,
                threshold=20.0,
                smooth=1,
            ),
        )
        self.assertEqual(len(rising.selected), 1)
        self.assertAlmostEqual(rising.selected[0].x, 79.5, delta=0.6)

    def test_strip_projection_suppresses_isolated_noise(self):
        img = self._step_image()
        img[50, 20] = 255  # 单点亮噪声，正好落在卡尺采样线上

        # 单线 (width=1)：先误检出噪声边
        single = detect_caliper_edges(
            img,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_FIRST,
                polarity=POLARITY_DARK_TO_BRIGHT,
                threshold=40.0,
                smooth=3,
                width=1,
            ),
        )
        self.assertTrue(single.found)
        self.assertLess(single.selected[0].x, 30.0)

        # 条带均值投影 (width=10)：噪声被平均掉，检出真实边
        projected = detect_caliper_edges(
            img,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_FIRST,
                polarity=POLARITY_DARK_TO_BRIGHT,
                threshold=40.0,
                smooth=3,
                width=10,
            ),
        )
        self.assertTrue(projected.found)
        self.assertAlmostEqual(projected.selected[0].x, 49.5, delta=0.8)
        self.assertGreater(projected.selected[0].x, 40.0)

    def test_narrow_band_signed_subpixel_and_plateau_center(self):
        # 2px 极窄亮线：旧版 abs(gradient) 会因相邻反向梯度吞掉下降沿
        narrow = np.full((60, 60), 50, dtype=np.uint8)
        narrow[:, 30:32] = 200
        res = detect_caliper_edges(
            narrow,
            (10, 30),
            (50, 30),
            CaliperParams(
                mode=MODE_PAIR,
                pair_type=PAIR_BRIGHT_BAND,
                threshold=50.0,
                smooth=1,
                width=1,
                min_width=1,
                max_width=10,
            ),
        )
        self.assertTrue(res.found)
        self.assertIsNotNone(res.selected_pair)
        self.assertAlmostEqual(res.selected_pair.edge1.x, 29.5, delta=0.1)
        self.assertAlmostEqual(res.selected_pair.edge2.x, 31.5, delta=0.1)
        self.assertAlmostEqual(res.selected_pair.width, 2.0, delta=0.1)

        # 宽线性斜坡（平顶梯度）：x=30..34 从 50 线性上升到 210，中心应在 x=32.0
        ramp = np.full((60, 70), 50, dtype=np.uint8)
        ramp[:, 31] = 90
        ramp[:, 32] = 130
        ramp[:, 33] = 170
        ramp[:, 34:] = 210
        res_ramp = detect_caliper_edges(
            ramp,
            (10, 30),
            (60, 30),
            CaliperParams(
                mode=MODE_FIRST,
                polarity=POLARITY_DARK_TO_BRIGHT,
                threshold=30.0,
                smooth=1,
                width=1,
            ),
        )
        self.assertTrue(res_ramp.found)
        self.assertAlmostEqual(res_ramp.selected[0].x, 32.0, delta=0.15)

    def test_pair_nested_inner_edge_and_scoring_modes(self):
        # 亮带 [30, 70) 内部存在轻微暗纹 [48, 52)，产生中间杂边
        img = np.full((80, 100), 40, dtype=np.uint8)
        img[:, 30:70] = 210
        img[:, 48:52] = 140

        # 允许跨杂边配对（默认）：应正确配对外轮廓 [30, 70)，宽约 40px
        nested = detect_caliper_edges(
            img,
            (10, 40),
            (90, 40),
            CaliperParams(
                mode=MODE_PAIR,
                pair_type=PAIR_BRIGHT_BAND,
                threshold=40.0,
                smooth=1,
                width=1,
                min_width=30,
                max_width=50,
                allow_nested_pairs=True,
            ),
        )
        self.assertTrue(nested.found)
        self.assertAlmostEqual(nested.selected_pair.width, 40.0, delta=1.0)
        self.assertAlmostEqual(nested.selected_pair.edge1.x, 29.5, delta=0.5)
        self.assertAlmostEqual(nested.selected_pair.edge2.x, 69.5, delta=0.5)

        # 关闭跨杂边配对：带内杂边打断相邻配对，无法满足 30~50px 宽度要求
        strict_adj = detect_caliper_edges(
            img,
            (10, 40),
            (90, 40),
            CaliperParams(
                mode=MODE_PAIR,
                pair_type=PAIR_BRIGHT_BAND,
                threshold=40.0,
                smooth=1,
                width=1,
                min_width=30,
                max_width=50,
                allow_nested_pairs=False,
            ),
        )
        self.assertFalse(strict_adj.found)

        # 两条亮带：左侧宽 12px（强对比 200），中间宽 24px（中等对比 140，居中于 x=60）
        multi = np.full((80, 120), 20, dtype=np.uint8)
        multi[:, 20:32] = 220
        multi[:, 48:72] = 160

        by_strongest = detect_caliper_edges(
            multi,
            (10, 40),
            (110, 40),
            CaliperParams(
                mode=MODE_PAIR,
                threshold=40.0,
                smooth=1,
                width=1,
                min_width=8,
                max_width=35,
                pair_score_mode=PAIR_SCORE_STRONGEST,
            ),
        )
        self.assertTrue(by_strongest.found)
        self.assertAlmostEqual(by_strongest.selected_pair.width, 12.0, delta=0.8)

        by_center = detect_caliper_edges(
            multi,
            (10, 40),
            (110, 40),
            CaliperParams(
                mode=MODE_PAIR,
                threshold=40.0,
                smooth=1,
                width=1,
                min_width=8,
                max_width=35,
                pair_score_mode=PAIR_SCORE_NEAREST_CENTER,
            ),
        )
        self.assertTrue(by_center.found)
        self.assertAlmostEqual(by_center.selected_pair.center_x, 59.5, delta=1.0)
        self.assertAlmostEqual(by_center.selected_pair.width, 24.0, delta=0.8)

        by_target = detect_caliper_edges(
            multi,
            (10, 40),
            (110, 40),
            CaliperParams(
                mode=MODE_PAIR,
                threshold=40.0,
                smooth=1,
                width=1,
                min_width=8,
                max_width=35,
                pair_score_mode=PAIR_SCORE_TARGET_WIDTH,
                target_width=24.0,
            ),
        )
        self.assertTrue(by_target.found)
        self.assertAlmostEqual(by_target.selected_pair.width, 24.0, delta=0.8)

    def test_strip_near_image_border_excludes_out_of_bounds_rows(self):
        # 顶部第一行有单像素亮线，其余背景 50，x=50 处有真实阶跃 50->200
        img = np.full((60, 100), 50, dtype=np.uint8)
        img[:, 50:] = 200
        img[0, :50] = 250
        # 贴近顶边 y=1 画宽 21px 卡尺：若边界复制加权会拉高 y=0 亮线权重；
        # 剔除越界行后只有 1/12 行受影响，仍稳定检出真实阶跃
        res = detect_caliper_edges(
            img,
            (10, 1),
            (90, 1),
            CaliperParams(
                mode=MODE_FIRST,
                polarity=POLARITY_DARK_TO_BRIGHT,
                threshold=80.0,
                smooth=3,
                width=21,
            ),
        )
        self.assertTrue(res.found)
        self.assertAlmostEqual(res.selected[0].x, 49.5, delta=0.8)

    def test_miss_hint_min_hit_threshold(self):
        img = self._step_image()

        # 阈值 200 高于匹配极性最大灰度差 (150)：未命中但给出最低可命中阈值
        high = detect_caliper_edges(
            img,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_FIRST,
                polarity=POLARITY_DARK_TO_BRIGHT,
                threshold=200.0,
                smooth=3,
                width=1,
            ),
        )
        self.assertFalse(high.found)
        self.assertIsNotNone(high.min_hit_threshold)
        self.assertAlmostEqual(high.min_hit_threshold, 150.0, delta=1.0)
        self.assertGreaterEqual(high.max_contrast, high.min_hit_threshold)
        self.assertGreater(high.max_gradient, 50.0)

        # 同一参数阈值降到可命中范围：结果仍报告同一最低阈值
        ok = detect_caliper_edges(
            img,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_FIRST,
                polarity=POLARITY_DARK_TO_BRIGHT,
                threshold=100.0,
                smooth=3,
                width=1,
            ),
        )
        self.assertTrue(ok.found)
        self.assertAlmostEqual(ok.min_hit_threshold, high.min_hit_threshold, places=4)

        # 极性反向：没有满足极性的梯度峰
        reversed_pol = detect_caliper_edges(
            img,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_FIRST,
                polarity=POLARITY_BRIGHT_TO_DARK,
                threshold=20.0,
                smooth=3,
                width=1,
            ),
        )
        self.assertFalse(reversed_pol.found)
        self.assertIsNone(reversed_pol.min_hit_threshold)
        self.assertGreater(reversed_pol.max_gradient, 50.0)
        self.assertAlmostEqual(reversed_pol.max_contrast, 150.0, delta=1.0)

    def test_span_contrast(self):
        img = self._step_image()
        # span=2：i-2 与 i+2 跨 4px，灰度差仍为 150
        res = detect_caliper_edges(
            img,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_FIRST,
                polarity=POLARITY_DARK_TO_BRIGHT,
                threshold=140.0,
                smooth=3,
                width=1,
                span=2,
            ),
        )
        self.assertTrue(res.found)
        self.assertAlmostEqual(res.selected[0].contrast, 150.0, delta=1.0)
        self.assertAlmostEqual(res.selected[0].x, 49.5, delta=0.8)

        # 短线段相对跨度过短
        short = detect_caliper_edges(
            img,
            (10, 50),
            (20, 50),
            CaliperParams(span=10),
        )
        self.assertFalse(short.found)
        self.assertEqual(short.message, "卡尺过短或对比跨度 k 过大")

    def test_pair_bright_and_dark_band(self):
        # 亮带：背景 50，中间列 40..59 为 200
        bright = np.full((100, 100), 50, dtype=np.uint8)
        bright[:, 40:60] = 200
        res = detect_caliper_edges(
            bright,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_PAIR,
                pair_type=PAIR_BRIGHT_BAND,
                threshold=50.0,
                smooth=3,
                width=1,
            ),
        )
        self.assertTrue(res.found)
        self.assertEqual(len(res.selected), 2)
        pair = res.selected_pair
        self.assertIsNotNone(pair)
        self.assertAlmostEqual(pair.width, 20.0, delta=1.0)
        self.assertGreater(pair.edge1.contrast, 0.0)
        self.assertLess(pair.edge2.contrast, 0.0)
        self.assertAlmostEqual(pair.edge1.x, 39.5, delta=0.8)
        self.assertAlmostEqual(pair.edge2.x, 59.5, delta=0.8)
        self.assertAlmostEqual(pair.center_x, 49.5, delta=0.8)
        self.assertAlmostEqual(pair.center_y, 50.0, delta=1e-3)
        self.assertAlmostEqual(pair.center_offset, 0.5, delta=0.8)

        # 亮带图按暗带配对：失败
        wrong_type = detect_caliper_edges(
            bright,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_PAIR,
                pair_type=PAIR_DARK_BAND,
                threshold=50.0,
                smooth=3,
                width=1,
            ),
        )
        self.assertFalse(wrong_type.found)
        self.assertIsNone(wrong_type.selected_pair)
        self.assertEqual(wrong_type.message, "未找到符合条件的边缘对")

        # 暗带：背景 200，中间列 40..59 为 50
        dark = np.full((100, 100), 200, dtype=np.uint8)
        dark[:, 40:60] = 50
        res_dark = detect_caliper_edges(
            dark,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_PAIR,
                pair_type=PAIR_DARK_BAND,
                threshold=50.0,
                smooth=3,
                width=1,
            ),
        )
        self.assertTrue(res_dark.found)
        pair_dark = res_dark.selected_pair
        self.assertIsNotNone(pair_dark)
        self.assertAlmostEqual(pair_dark.width, 20.0, delta=1.0)
        self.assertLess(pair_dark.edge1.contrast, 0.0)
        self.assertGreater(pair_dark.edge2.contrast, 0.0)

    def test_pair_width_center_and_threshold_constraints(self):
        bright = np.full((100, 100), 50, dtype=np.uint8)
        bright[:, 40:60] = 200

        # 宽度范围过滤
        too_narrow = detect_caliper_edges(
            bright,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_PAIR, threshold=50.0, smooth=3, width=1, min_width=25
            ),
        )
        self.assertFalse(too_narrow.found)
        self.assertIsNone(too_narrow.min_hit_threshold)
        self.assertEqual(too_narrow.message, "未找到符合条件的边缘对")

        too_wide = detect_caliper_edges(
            bright,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_PAIR, threshold=50.0, smooth=3, width=1, max_width=15
            ),
        )
        self.assertFalse(too_wide.found)

        in_range = detect_caliper_edges(
            bright,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_PAIR,
                threshold=50.0,
                smooth=3,
                width=1,
                min_width=15,
                max_width=25,
            ),
        )
        self.assertTrue(in_range.found)

        # 中心偏移约束：亮带偏左，中心距线段中点约 20.5px
        shifted = np.full((100, 100), 50, dtype=np.uint8)
        shifted[:, 20:40] = 200
        offset_fail = detect_caliper_edges(
            shifted,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_PAIR,
                threshold=50.0,
                smooth=3,
                width=1,
                max_center_offset=5,
            ),
        )
        self.assertFalse(offset_fail.found)
        offset_pass = detect_caliper_edges(
            shifted,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_PAIR,
                threshold=50.0,
                smooth=3,
                width=1,
                max_center_offset=25,
            ),
        )
        self.assertTrue(offset_pass.found)
        self.assertAlmostEqual(
            offset_pass.selected_pair.center_offset, 20.5, delta=1.0
        )

        # 阈值过高：给出潜在配对的最低可命中阈值（两侧较弱边灰度差约 150）
        threshold_high = detect_caliper_edges(
            bright,
            (10, 50),
            (90, 50),
            CaliperParams(
                mode=MODE_PAIR, threshold=200.0, smooth=3, width=1
            ),
        )
        self.assertFalse(threshold_high.found)
        self.assertIsNotNone(threshold_high.min_hit_threshold)
        self.assertAlmostEqual(
            threshold_high.min_hit_threshold, 150.0, delta=1.0
        )

    def test_no_smoothing_and_odd_normalization(self):
        params = CaliperParams(smooth=4, threshold=300, mode="bad", width=100, span=99)
        normalized = params.normalized()
        self.assertEqual(normalized.smooth, 5)
        self.assertEqual(normalized.threshold, 255.0)
        self.assertEqual(normalized.mode, MODE_FIRST)
        self.assertEqual(normalized.width, 100)
        self.assertEqual(CaliperParams().width, 10)
        self.assertEqual(CaliperParams(width=0).normalized().width, 1)
        self.assertEqual(CaliperParams(width=100, sample_count=200).normalized().sample_count, 100)
        self.assertEqual(CaliperParams(sample_count=0).normalized().sample_count, 1)
        self.assertEqual(normalized.span, 10)
        self.assertEqual(CaliperParams().span, 1)
        self.assertEqual(CaliperParams(span=0).normalized().span, 1)
        self.assertEqual(CaliperParams(span=99).normalized().span, 10)
        copied = CaliperParams(width=7, span=3).copy()
        self.assertEqual(copied.width, 7)
        self.assertEqual(copied.span, 3)

        # 边缘对参数裁剪与复制
        pair_norm = CaliperParams(
            min_width=100,
            max_width=10,
            max_center_offset=-5,
            pair_type="bad",
            pair_score_mode="bad",
            target_width=-3.0,
            allow_nested_pairs=False,
        ).normalized()
        self.assertEqual(pair_norm.min_width, 100)
        self.assertEqual(pair_norm.max_width, 100)
        self.assertEqual(pair_norm.max_center_offset, 0)
        self.assertEqual(pair_norm.pair_type, PAIR_BRIGHT_BAND)
        self.assertEqual(pair_norm.pair_score_mode, PAIR_SCORE_STRONGEST)
        self.assertEqual(pair_norm.target_width, 1.0)
        self.assertFalse(pair_norm.allow_nested_pairs)
        self.assertEqual(CaliperParams().min_width, 1)
        self.assertEqual(CaliperParams().max_width, 50)
        self.assertEqual(CaliperParams().max_center_offset, 0)
        self.assertEqual(CaliperParams().pair_score_mode, PAIR_SCORE_STRONGEST)
        self.assertTrue(CaliperParams().allow_nested_pairs)
        copied_pair = CaliperParams(
            pair_type=PAIR_DARK_BAND,
            min_width=5,
            max_width=30,
            max_center_offset=8,
            pair_score_mode=PAIR_SCORE_TARGET_WIDTH,
            target_width=18.0,
            allow_nested_pairs=False,
        ).copy()
        self.assertEqual(copied_pair.pair_type, PAIR_DARK_BAND)
        self.assertEqual(copied_pair.min_width, 5)
        self.assertEqual(copied_pair.max_width, 30)
        self.assertEqual(copied_pair.max_center_offset, 8)
        self.assertEqual(copied_pair.pair_score_mode, PAIR_SCORE_TARGET_WIDTH)
        self.assertEqual(copied_pair.target_width, 18.0)
        self.assertFalse(copied_pair.allow_nested_pairs)

    def test_invalid_inputs(self):
        res_none = detect_caliper_edges(None, (0, 0), (10, 0))
        self.assertFalse(res_none.found)
        self.assertEqual(res_none.message, "无可用图像")
        self.assertEqual(res_none.max_gradient, 0.0)
        self.assertEqual(res_none.max_contrast, 0.0)
        self.assertIsNone(res_none.min_hit_threshold)

        img = self._step_image()
        res_short = detect_caliper_edges(img, (10, 10), (10, 10))
        self.assertFalse(res_short.found)
        self.assertEqual(res_short.message, "卡尺长度过短")


class TestHistoryManager(unittest.TestCase):
    def test_undo_redo(self):
        mgr = HistoryManager(max_history=5)
        img1 = np.full((10, 10), 10, dtype=np.uint8)
        img2 = np.full((10, 10), 20, dtype=np.uint8)
        img3 = np.full((10, 10), 30, dtype=np.uint8)

        mgr.set_initial_image(img1)
        self.assertFalse(mgr.can_undo())
        self.assertFalse(mgr.can_redo())

        mgr.push_state(img2, "Step 2")
        self.assertTrue(mgr.can_undo())
        self.assertEqual(mgr.current_image[0, 0], 20)

        mgr.push_state(img3, "Step 3")
        self.assertEqual(mgr.current_image[0, 0], 30)

        # Undo to step 2
        res2 = mgr.undo()
        self.assertEqual(res2[0, 0], 20)
        self.assertTrue(mgr.can_redo())

        # Undo to step 1
        res1 = mgr.undo()
        self.assertEqual(res1[0, 0], 10)
        self.assertFalse(mgr.can_undo())

        # Redo to step 2
        redo_res = mgr.redo()
        self.assertEqual(redo_res[0, 0], 20)

        # Reset to original
        reset_res = mgr.reset_to_original()
        self.assertEqual(reset_res[0, 0], 10)


class TestIOUtils(unittest.TestCase):
    def test_save_and_read(self):
        test_img = np.zeros((64, 64, 3), dtype=np.uint8)
        test_img[:, :] = [12, 34, 56]

        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = os.path.join(tmpdir, "测试中文路径_test.png")
            success = save_image(file_path, test_img)
            self.assertTrue(success)
            self.assertTrue(os.path.exists(file_path))

            loaded = read_image(file_path)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.shape, (64, 64, 3))
            self.assertEqual(int(loaded[0, 0, 0]), 12)
            self.assertEqual(int(loaded[0, 0, 1]), 34)
            self.assertEqual(int(loaded[0, 0, 2]), 56)

    def test_pixel_info(self):
        bgr = np.zeros((10, 10, 3), dtype=np.uint8)
        # Set pixel (3, 4) to pure Red (BGR = 0, 0, 255)
        bgr[4, 3] = [0, 0, 255]
        info = get_pixel_info(bgr, 3, 4)
        self.assertIsNotNone(info)
        self.assertEqual(info["x"], 3)
        self.assertEqual(info["y"], 4)
        self.assertEqual(info["r"], 255)
        self.assertEqual(info["g"], 0)
        self.assertEqual(info["b"], 0)
        # Expected gray for pure red: round(0.299 * 255) = 76
        self.assertEqual(info["gray"], 76)

        # Out of bounds test
        self.assertIsNone(get_pixel_info(bgr, -1, 0))
        self.assertIsNone(get_pixel_info(bgr, 10, 10))

    def test_qimage_conversion(self):
        bgr = np.zeros((20, 30, 3), dtype=np.uint8)
        qimg = cv_to_qimage(bgr)
        self.assertFalse(qimg.isNull())
        self.assertEqual(qimg.width(), 30)
        self.assertEqual(qimg.height(), 20)


if __name__ == "__main__":
    unittest.main()
