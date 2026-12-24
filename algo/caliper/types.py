# -*- coding: utf-8 -*-
"""1D 卡尺强类型枚举、参数配置与多条带测量结果结构。

枚举继承自 ``(str, Enum)``，既支持与 ``algo.yolo26`` 一致的强类型校验与 IDE 补全，
又平滑兼容历史字符串常量与 JSON 序列化。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class CaliperMode(str, Enum):
    """边缘选择与测量模式。"""

    FIRST = "first"  # 沿搜索方向第一条满足条件的边
    STRONGEST = "strongest"  # 灰度差最强的边
    ALL = "all"  # 全部满足条件的边
    PAIR = "pair"  # 边缘对（亮带 / 暗带）


class CaliperPolarity(str, Enum):
    """单边模式下的灰度变化极性。"""

    BRIGHT_TO_DARK = "bright_to_dark"  # 亮→暗（灰度下降）
    DARK_TO_BRIGHT = "dark_to_bright"  # 暗→亮（灰度上升）


class PairBandType(str, Enum):
    """边缘对模式下的条带明暗类型。"""

    BRIGHT_BAND = "bright_band"  # 亮带：暗→亮→暗
    DARK_BAND = "dark_band"  # 暗带：亮→暗→亮


class PairScoreMode(str, Enum):
    """多组候选边缘对的优选策略。"""

    STRONGEST = "strongest"  # 两侧最弱边对比度最大
    NEAREST_CENTER = "nearest_center"  # 配对中心最接近线段中点
    TARGET_WIDTH = "target_width"  # 宽度最接近 target_width


# 兼容旧版字符串常量导出（实际为对应的 str-Enum 成员）
MODE_FIRST = CaliperMode.FIRST
MODE_STRONGEST = CaliperMode.STRONGEST
MODE_ALL = CaliperMode.ALL
MODE_PAIR = CaliperMode.PAIR

POLARITY_BRIGHT_TO_DARK = CaliperPolarity.BRIGHT_TO_DARK
POLARITY_DARK_TO_BRIGHT = CaliperPolarity.DARK_TO_BRIGHT

PAIR_BRIGHT_BAND = PairBandType.BRIGHT_BAND
PAIR_DARK_BAND = PairBandType.DARK_BAND

PAIR_SCORE_STRONGEST = PairScoreMode.STRONGEST
PAIR_SCORE_NEAREST_CENTER = PairScoreMode.NEAREST_CENTER
PAIR_SCORE_TARGET_WIDTH = PairScoreMode.TARGET_WIDTH

VALID_MODES = tuple(CaliperMode)
VALID_POLARITIES = tuple(CaliperPolarity)
VALID_PAIR_TYPES = tuple(PairBandType)
VALID_PAIR_SCORE_MODES = tuple(PairScoreMode)


def _coerce_enum(value: Any, enum_cls, default):
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            return enum_cls(value.strip().lower())
        except ValueError:
            return default
    return default


@dataclass
class CaliperParams:
    """单个卡尺的检测参数，支持多条带分区采样（``sample_count``）。"""

    mode: CaliperMode = CaliperMode.FIRST
    polarity: CaliperPolarity = CaliperPolarity.BRIGHT_TO_DARK
    threshold: float = 20.0
    smooth: int = 3
    width: int = 10
    span: int = 1
    sample_count: int = 1  # 将投影宽度 width 沿法向均分为 sample_count 个子条带独立找边
    pair_type: PairBandType = PairBandType.BRIGHT_BAND
    min_width: int = 1
    max_width: int = 50
    max_center_offset: int = 0
    pair_score_mode: PairScoreMode = PairScoreMode.STRONGEST
    target_width: float = 20.0
    allow_nested_pairs: bool = True

    def normalized(self) -> "CaliperParams":
        mode = _coerce_enum(self.mode, CaliperMode, CaliperMode.FIRST)
        polarity = _coerce_enum(
            self.polarity, CaliperPolarity, CaliperPolarity.BRIGHT_TO_DARK
        )
        threshold = float(self.threshold)
        if not math.isfinite(threshold):
            threshold = 0.0
        threshold = min(255.0, max(0.0, threshold))
        try:
            smooth = int(round(float(self.smooth)))
        except (TypeError, ValueError):
            smooth = 3
        smooth = min(15, max(1, smooth))
        if smooth % 2 == 0:
            smooth += 1
        try:
            width = int(round(float(self.width)))
        except (TypeError, ValueError):
            width = 10
        # 算法层不人为限制投影宽度上限，便于跨项目在大尺寸 ROI 上使用
        width = max(1, width)
        try:
            span = int(round(float(self.span)))
        except (TypeError, ValueError):
            span = 1
        span = min(10, max(1, span))
        try:
            sample_count = int(round(float(self.sample_count)))
        except (TypeError, ValueError):
            sample_count = 1
        sample_count = min(width, max(1, sample_count))
        pair_type = _coerce_enum(
            self.pair_type, PairBandType, PairBandType.BRIGHT_BAND
        )
        try:
            min_width = int(round(float(self.min_width)))
        except (TypeError, ValueError):
            min_width = 1
        min_width = max(1, min_width)
        try:
            max_width = int(round(float(self.max_width)))
        except (TypeError, ValueError):
            max_width = 50
        max_width = max(min_width, max(1, max_width))
        try:
            max_center_offset = int(round(float(self.max_center_offset)))
        except (TypeError, ValueError):
            max_center_offset = 0
        max_center_offset = max(0, max_center_offset)
        pair_score_mode = _coerce_enum(
            self.pair_score_mode, PairScoreMode, PairScoreMode.STRONGEST
        )
        try:
            target_width = float(self.target_width)
            if not math.isfinite(target_width):
                target_width = 20.0
        except (TypeError, ValueError):
            target_width = 20.0
        target_width = max(1.0, target_width)
        allow_nested_pairs = bool(self.allow_nested_pairs)
        return CaliperParams(
            mode=mode,
            polarity=polarity,
            threshold=threshold,
            smooth=smooth,
            width=width,
            span=span,
            sample_count=sample_count,
            pair_type=pair_type,
            min_width=min_width,
            max_width=max_width,
            max_center_offset=max_center_offset,
            pair_score_mode=pair_score_mode,
            target_width=target_width,
            allow_nested_pairs=allow_nested_pairs,
        )

    def copy(self) -> "CaliperParams":
        return CaliperParams(
            mode=self.mode,
            polarity=self.polarity,
            threshold=self.threshold,
            smooth=self.smooth,
            width=self.width,
            span=self.span,
            sample_count=self.sample_count,
            pair_type=self.pair_type,
            min_width=self.min_width,
            max_width=self.max_width,
            max_center_offset=self.max_center_offset,
            pair_score_mode=self.pair_score_mode,
            target_width=self.target_width,
            allow_nested_pairs=self.allow_nested_pairs,
        )

    def to_dict(self) -> Dict[str, Any]:
        p = self.normalized()
        return {
            "mode": p.mode.value,
            "polarity": p.polarity.value,
            "threshold": p.threshold,
            "smooth": p.smooth,
            "width": p.width,
            "span": p.span,
            "sample_count": p.sample_count,
            "pair_type": p.pair_type.value,
            "min_width": p.min_width,
            "max_width": p.max_width,
            "max_center_offset": p.max_center_offset,
            "pair_score_mode": p.pair_score_mode.value,
            "target_width": p.target_width,
            "allow_nested_pairs": p.allow_nested_pairs,
        }


@dataclass
class CaliperEdge:
    """一条检测到的亚像素边缘。"""

    index: int  # 在所属条带内沿搜索方向从 1 开始编号
    t: float  # 沿线距离（像素，从起点算起）
    x: float  # 图像坐标 x
    y: float  # 图像坐标 y
    gray: float  # 边缘处灰度（原始剖面插值）
    gradient: float  # 带符号平滑梯度（灰度/像素，用于峰定位与亚像素）
    contrast: float = 0.0  # 带符号原始灰度差（灰度级，阈值与强度口径）
    strip_index: int = 0  # 所属子条带编号（从 0 开始）

    @property
    def strength(self) -> float:
        return abs(self.contrast)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "strip_index": self.strip_index,
            "t": self.t,
            "x": self.x,
            "y": self.y,
            "gray": self.gray,
            "gradient": self.gradient,
            "contrast": self.contrast,
            "strength": self.strength,
        }


@dataclass
class CaliperPair:
    """一对边缘（边缘对）及派生测量值。"""

    edge1: CaliperEdge
    edge2: CaliperEdge
    width: float
    center_t: float
    center_x: float
    center_y: float
    center_offset: float
    strip_index: int = 0

    @property
    def min_contrast(self) -> float:
        return min(self.edge1.strength, self.edge2.strength)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strip_index": self.strip_index,
            "edge1": self.edge1.to_dict(),
            "edge2": self.edge2.to_dict(),
            "width": self.width,
            "center_t": self.center_t,
            "center_x": self.center_x,
            "center_y": self.center_y,
            "center_offset": self.center_offset,
            "min_contrast": self.min_contrast,
        }


@dataclass
class CaliperStripResult:
    """单个投影子条带的独立检测结果。"""

    strip_index: int
    row_start: int
    row_stop: int
    offset_start: float  # 子条带相对主线的法向起始偏移（px）
    offset_stop: float  # 子条带相对主线的法向终止偏移（px）
    center_offset: float  # 子条带中心相对主线的法向偏移（px）
    start: Tuple[float, float]
    end: Tuple[float, float]
    samples: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    smoothed: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    gradient: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    candidates: List[CaliperEdge] = field(default_factory=list)
    selected: List[CaliperEdge] = field(default_factory=list)
    pairs: List[CaliperPair] = field(default_factory=list)
    selected_pair: Optional[CaliperPair] = None
    found: bool = False
    message: str = ""
    max_gradient: float = 0.0
    max_contrast: float = 0.0
    min_hit_threshold: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strip_index": self.strip_index,
            "row_start": self.row_start,
            "row_stop": self.row_stop,
            "offset_start": self.offset_start,
            "offset_stop": self.offset_stop,
            "center_offset": self.center_offset,
            "start": [self.start[0], self.start[1]],
            "end": [self.end[0], self.end[1]],
            "found": self.found,
            "message": self.message,
            "selected": [edge.to_dict() for edge in self.selected],
            "selected_pair": self.selected_pair.to_dict() if self.selected_pair is not None else None,
        }


@dataclass
class CaliperResult:
    """一次卡尺检测的完整输出；``strips`` 保存全部子条带结果。"""

    start: Tuple[float, float] = field(default_factory=lambda: (0.0, 0.0))
    end: Tuple[float, float] = field(default_factory=lambda: (0.0, 0.0))
    length: float = 0.0
    params: CaliperParams = field(default_factory=CaliperParams)
    positions: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    samples: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    smoothed: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    gradient: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    candidates: List[CaliperEdge] = field(default_factory=list)
    selected: List[CaliperEdge] = field(default_factory=list)
    pairs: List[CaliperPair] = field(default_factory=list)
    selected_pair: Optional[CaliperPair] = None
    strips: List[CaliperStripResult] = field(default_factory=list)
    found: bool = False
    message: str = ""
    max_gradient: float = 0.0
    max_contrast: float = 0.0
    min_hit_threshold: Optional[float] = None

    @property
    def sample_count(self) -> int:
        """实际参与采样的子条带数量。"""
        return len(self.strips)

    @property
    def found_sample_count(self) -> int:
        """至少命中一个目标的子条带数量。"""
        return sum(1 for strip in self.strips if strip.found)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start": [self.start[0], self.start[1]],
            "end": [self.end[0], self.end[1]],
            "length": self.length,
            "params": self.params.to_dict(),
            "found": self.found,
            "sample_count": self.sample_count,
            "found_sample_count": self.found_sample_count,
            "message": self.message,
            "selected": [edge.to_dict() for edge in self.selected],
            "pairs": [pair.to_dict() for pair in self.pairs],
            "selected_pair": self.selected_pair.to_dict() if self.selected_pair is not None else None,
            "strips": [strip.to_dict() for strip in self.strips],
        }
