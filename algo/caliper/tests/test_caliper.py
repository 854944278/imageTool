# -*- coding: utf-8 -*-
"""algo.caliper 独立单元测试：验证强类型枚举、多条带分区采样、倾斜边与解耦边界。"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

_PACKAGE_PARENT = str(Path(__file__).resolve().parents[3])
if _PACKAGE_PARENT not in sys.path:
    sys.path.insert(0, _PACKAGE_PARENT)

from algo.caliper import (
    CaliperMode,
    CaliperParams,
    CaliperPolarity,
    MODE_PAIR,
    PAIR_BRIGHT_BAND,
    PAIR_SCORE_TARGET_WIDTH,
    POLARITY_DARK_TO_BRIGHT,
    PairBandType,
    PairScoreMode,
    detect_caliper_edges,
)


class TestAlgoCaliper(unittest.TestCase):
    def test_enum_and_string_compatibility_and_serialization(self):
        # 枚举与旧字符串常量互通
        self.assertIs(MODE_PAIR, CaliperMode.PAIR)
        self.assertEqual(CaliperMode.PAIR, "pair")
        self.assertEqual(CaliperPolarity.DARK_TO_BRIGHT, "dark_to_bright")
        self.assertEqual(PairBandType.BRIGHT_BAND, "bright_band")
        self.assertEqual(PairScoreMode.TARGET_WIDTH, "target_width")

        p = CaliperParams(
            mode="pair",
            polarity="dark_to_bright",
            pair_type="bright_band",
            pair_score_mode="target_width",
            width=120,
            sample_count=6,
        ).normalized()
        self.assertIsInstance(p.mode, CaliperMode)
        self.assertIsInstance(p.polarity, CaliperPolarity)
        self.assertIsInstance(p.pair_type, PairBandType)
        self.assertIsInstance(p.pair_score_mode, PairScoreMode)
        # 算法层不再受 51px 上限约束
        self.assertEqual(p.width, 120)
        self.assertEqual(p.sample_count, 6)

        # sample_count > width 时安全钳制到 width
        clamped = CaliperParams(width=4, sample_count=10).normalized()
        self.assertEqual(clamped.sample_count, 4)

        # JSON 可直接序列化
        snap = json.loads(json.dumps(p.to_dict()))
        self.assertEqual(snap["mode"], "pair")
        self.assertEqual(snap["sample_count"], 6)

    def test_multi_strip_tracks_slanted_edge(self):
        # 构造倾斜阶跃边：x >= 100 + 0.5 * (y - 100) 为亮区 200，其余为暗区 40
        yy, xx = np.mgrid[0:200, 0:200]
        img = np.where(xx >= 100.0 + 0.5 * (yy - 100.0), 200, 40).astype(np.uint8)

        # 沿 y=100 水平扫描，带宽 80，分 4 个子条带（每区高 20px）
        params = CaliperParams(
            mode=CaliperMode.STRONGEST,
            polarity=CaliperPolarity.DARK_TO_BRIGHT,
            threshold=20.0,
            smooth=3,
            width=80,
            span=1,
            sample_count=4,
        )
        res = detect_caliper_edges(img, (20, 100), (180, 100), params)
        self.assertTrue(res.found)
        self.assertEqual(res.sample_count, 4)
        self.assertEqual(res.found_sample_count, 4)
        self.assertEqual(len(res.selected), 4)

        # 每个分区检测到的边应精确落在对应 y 处的斜线上
        for strip in res.strips:
            self.assertTrue(strip.found)
            edge = strip.selected[0]
            expected_x = 100.0 + 0.5 * (edge.y - 100.0)
            self.assertAlmostEqual(edge.x, expected_x, delta=1.2)
            self.assertEqual(edge.strip_index, strip.strip_index)

        # 子条带中心 y 坐标应严格递增覆盖整个带宽
        ys = [edge.y for edge in res.selected]
        self.assertEqual(ys, sorted(ys))
        self.assertAlmostEqual(ys[-1] - ys[0], 60.0, delta=1.0)

        # 结果快照包含完整分区信息
        data = json.loads(json.dumps(res.to_dict()))
        self.assertEqual(data["sample_count"], 4)
        self.assertEqual(data["found_sample_count"], 4)
        self.assertEqual(len(data["strips"]), 4)

    def test_multi_strip_partial_hit_and_strip_coverage(self):
        # 仅在 y in [60, 100) 上半区存在边缘，下半区 y in [100, 140) 为纯暗背景
        img = np.full((200, 200), 40, dtype=np.uint8)
        img[60:100, 100:] = 200

        params = CaliperParams(
            mode=CaliperMode.FIRST,
            polarity=POLARITY_DARK_TO_BRIGHT,
            threshold=30.0,
            width=80,
            sample_count=4,
        )
        res = detect_caliper_edges(img, (20, 100), (180, 100), params)
        self.assertTrue(res.found)
        self.assertEqual(res.sample_count, 4)
        self.assertEqual(res.found_sample_count, 2)
        self.assertEqual([s.found for s in res.strips], [True, True, False, False])
        # 验证行分区连续覆盖 [0, 80) 无遗漏、无重叠
        self.assertEqual(res.strips[0].row_start, 0)
        self.assertEqual(res.strips[-1].row_stop, 80)
        for prev, curr in zip(res.strips, res.strips[1:]):
            self.assertEqual(prev.row_stop, curr.row_start)
            self.assertAlmostEqual(prev.offset_stop, curr.offset_start, places=6)

    def test_multi_strip_pair_mode(self):
        # 竖直亮带 x in [80, 120)，带宽 60 分 3 个子条带
        img = np.full((200, 200), 40, dtype=np.uint8)
        img[:, 80:120] = 210

        params = CaliperParams(
            mode=CaliperMode.PAIR,
            pair_type=PairBandType.BRIGHT_BAND,
            threshold=30.0,
            width=60,
            sample_count=3,
            min_width=10,
            max_width=80,
        )
        res = detect_caliper_edges(img, (20, 100), (180, 100), params)
        self.assertTrue(res.found)
        self.assertEqual(res.sample_count, 3)
        self.assertEqual(res.found_sample_count, 3)
        self.assertEqual(len(res.pairs), 3)
        self.assertEqual(len(res.selected), 6)
        for idx, pair in enumerate(res.pairs):
            self.assertEqual(pair.strip_index, idx)
            self.assertAlmostEqual(pair.width, 40.0, delta=1.5)
            self.assertAlmostEqual(pair.center_x, 99.5, delta=1.0)

    def test_diagonal_multi_strip_and_decoupling(self):
        # 45 度对角亮暗分界：x + y >= 200 为亮区 200
        yy, xx = np.mgrid[0:200, 0:200]
        img = np.where(xx + yy >= 200, 200, 40).astype(np.uint8)
        params = CaliperParams(
            mode=CaliperMode.STRONGEST,
            polarity=CaliperPolarity.DARK_TO_BRIGHT,
            threshold=20.0,
            width=30,
            sample_count=3,
        )
        res = detect_caliper_edges(img, (50, 50), (150, 150), params)
        self.assertTrue(res.found)
        self.assertEqual(res.found_sample_count, 3)
        for strip in res.strips:
            edge = strip.selected[0]
            self.assertAlmostEqual(edge.x + edge.y, 200.0, delta=2.0)

        # 确认独立算子不依赖 imageTool 的 core / gui / PyQt6
        self.assertNotIn("core", sys.modules)
        self.assertNotIn("gui", sys.modules)


if __name__ == "__main__":
    unittest.main()
