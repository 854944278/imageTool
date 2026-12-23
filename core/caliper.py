"""1D 卡尺（Caliper）边缘检测核心算法，不依赖 Qt。

用法：
    params = CaliperParams(mode=MODE_STRONGEST, polarity=POLARITY_DARK_TO_BRIGHT,
                           threshold=20.0, smooth=3, width=10, span=1)
    result = detect_caliper_edges(img, (x0, y0), (x1, y1), params)

约定：
- 沿线段起点 -> 终点方向采样；width 为垂直搜索方向的投影条带宽度（像素），
  条带内多行按列取灰度均值得到 1D 原始剖面（width=1 退化为单线采样）。
- smooth 为原始剖面上的 1D 高斯核点数（奇数，1=不平滑），仅用于稳定梯度峰定位
  与亚像素，不压低阈值。
- 阈值口径为“原始灰度差”：span=k 时比较未平滑剖面 s[i+k] - s[i-k]（灰度级），
  |s[i+k]-s[i-k]| >= threshold 且方向与极性一致才通过门限。
- 候选用平滑剖面中心差分梯度的局部极大值定位；梯度单位灰度/像素，
  正 = 沿搜索方向变亮，负 = 沿搜索方向变暗。
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import math

import cv2
import numpy as np

POLARITY_BRIGHT_TO_DARK = "bright_to_dark"
POLARITY_DARK_TO_BRIGHT = "dark_to_bright"

MODE_FIRST = "first"
MODE_STRONGEST = "strongest"
MODE_ALL = "all"
MODE_PAIR = "pair"

PAIR_BRIGHT_BAND = "bright_band"
PAIR_DARK_BAND = "dark_band"

VALID_MODES = (MODE_FIRST, MODE_STRONGEST, MODE_ALL, MODE_PAIR)
VALID_POLARITIES = (POLARITY_BRIGHT_TO_DARK, POLARITY_DARK_TO_BRIGHT)
VALID_PAIR_TYPES = (PAIR_BRIGHT_BAND, PAIR_DARK_BAND)


@dataclass
class CaliperParams:
    """单个卡尺的检测参数。"""

    mode: str = MODE_FIRST
    polarity: str = POLARITY_BRIGHT_TO_DARK
    threshold: float = 20.0
    smooth: int = 3
    width: int = 10
    span: int = 1
    pair_type: str = PAIR_BRIGHT_BAND
    min_width: int = 1
    max_width: int = 50
    max_center_offset: int = 0

    def normalized(self) -> "CaliperParams":
        mode = self.mode if self.mode in VALID_MODES else MODE_FIRST
        polarity = (
            self.polarity
            if self.polarity in VALID_POLARITIES
            else POLARITY_BRIGHT_TO_DARK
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
        width = min(51, max(1, width))
        try:
            span = int(round(float(self.span)))
        except (TypeError, ValueError):
            span = 1
        span = min(10, max(1, span))
        pair_type = (
            self.pair_type if self.pair_type in VALID_PAIR_TYPES else PAIR_BRIGHT_BAND
        )
        try:
            min_width = int(round(float(self.min_width)))
        except (TypeError, ValueError):
            min_width = 1
        min_width = min(1000, max(1, min_width))
        try:
            max_width = int(round(float(self.max_width)))
        except (TypeError, ValueError):
            max_width = 50
        max_width = min(1000, max(1, max_width))
        if max_width < min_width:
            max_width = min_width
        try:
            max_center_offset = int(round(float(self.max_center_offset)))
        except (TypeError, ValueError):
            max_center_offset = 0
        max_center_offset = min(1000, max(0, max_center_offset))
        return CaliperParams(
            mode=mode,
            polarity=polarity,
            threshold=threshold,
            smooth=smooth,
            width=width,
            span=span,
            pair_type=pair_type,
            min_width=min_width,
            max_width=max_width,
            max_center_offset=max_center_offset,
        )

    def copy(self) -> "CaliperParams":
        return CaliperParams(
            mode=self.mode,
            polarity=self.polarity,
            threshold=self.threshold,
            smooth=self.smooth,
            width=self.width,
            span=self.span,
            pair_type=self.pair_type,
            min_width=self.min_width,
            max_width=self.max_width,
            max_center_offset=self.max_center_offset,
        )


@dataclass
class CaliperEdge:
    """一条检测到的边缘。"""

    index: int  # 沿搜索方向从 1 开始编号
    t: float  # 沿线距离（像素，从起点算起）
    x: float  # 图像坐标 x
    y: float  # 图像坐标 y
    gray: float  # 边缘处灰度（原始剖面插值）
    gradient: float  # 带符号平滑梯度（灰度/像素，用于峰定位与亚像素）
    contrast: float = 0.0  # 带符号原始灰度差（灰度级，阈值与强度口径）

    @property
    def strength(self) -> float:
        return abs(self.contrast)


@dataclass
class CaliperPair:
    """一对相邻边缘（边缘对）及派生测量值。"""

    edge1: CaliperEdge
    edge2: CaliperEdge
    width: float
    center_t: float
    center_x: float
    center_y: float
    center_offset: float

    @property
    def min_contrast(self) -> float:
        return min(self.edge1.strength, self.edge2.strength)


@dataclass
class CaliperResult:
    """一次卡尺检测的完整输出（含剖面数据，供剖面图使用）。"""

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
    pairs: List["CaliperPair"] = field(default_factory=list)
    selected_pair: Optional["CaliperPair"] = None
    found: bool = False
    message: str = ""
    max_gradient: float = 0.0
    max_contrast: float = 0.0
    min_hit_threshold: Optional[float] = None


def _to_gray_float(img: np.ndarray) -> np.ndarray:
    if img is None:
        return None
    if img.ndim == 2:
        gray = img
    elif img.ndim == 3 and img.shape[2] == 1:
        gray = img[:, :, 0]
    elif img.ndim == 3 and img.shape[2] == 4:
        gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    elif img.ndim == 3:
        gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        return None
    return gray.astype(np.float32)


def _sample_profile(
    gray: np.ndarray,
    start: Tuple[float, float],
    end: Tuple[float, float],
    width: int = 1,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """沿线双线性采样；width>1 时对垂直方向条带内多行求均值投影。

    返回 (positions, samples, length)。
    """
    h, w = gray.shape[:2]
    sx, sy = float(start[0]), float(start[1])
    ex, ey = float(end[0]), float(end[1])
    dx, dy = ex - sx, ey - sy
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return (
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            0.0,
        )

    count = max(2, int(round(length)) + 1)
    positions = np.linspace(0.0, length, count, dtype=np.float32)
    base_xs = np.linspace(sx, ex, count, dtype=np.float64)
    base_ys = np.linspace(sy, ey, count, dtype=np.float64)

    width = int(width)
    width = min(51, max(1, width))
    if width <= 1:
        offsets = np.array([0.0], dtype=np.float64)
    else:
        offsets = np.linspace(
            -(width - 1) / 2.0, (width - 1) / 2.0, width, dtype=np.float64
        )

    # 垂直于搜索方向的单位法向量
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux

    acc = np.zeros(count, dtype=np.float64)
    for offset in offsets:
        xs = np.clip(base_xs + nx * offset, 0.0, w - 1.0)
        ys = np.clip(base_ys + ny * offset, 0.0, h - 1.0)
        x0 = np.floor(xs).astype(np.int32)
        y0 = np.floor(ys).astype(np.int32)
        x1 = np.minimum(x0 + 1, w - 1)
        y1 = np.minimum(y0 + 1, h - 1)
        fx = (xs - x0).astype(np.float32)
        fy = (ys - y0).astype(np.float32)

        v00 = gray[y0, x0]
        v01 = gray[y0, x1]
        v10 = gray[y1, x0]
        v11 = gray[y1, x1]
        line = (
            v00 * (1.0 - fx) * (1.0 - fy)
            + v01 * fx * (1.0 - fy)
            + v10 * (1.0 - fx) * fy
            + v11 * fx * fy
        )
        acc += line

    samples = (acc / float(offsets.size)).astype(np.float32)
    return positions, samples, float(length)


def _gaussian_smooth(profile: np.ndarray, window: int) -> np.ndarray:
    """1D 高斯平滑，边缘用端点值延拓，避免端点产生假边缘。"""
    n = profile.size
    if window <= 1 or n <= 1:
        return profile.astype(np.float32).copy()
    if window > n:
        window = n if n % 2 == 1 else n - 1
    if window <= 1:
        return profile.astype(np.float32).copy()
    sigma = max(0.5, window / 3.0)
    half = window // 2
    offsets = np.arange(-half, half + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(profile.astype(np.float32), half, mode="edge")
    smoothed = np.convolve(padded, kernel, mode="valid")
    return smoothed.astype(np.float32)


def _interp_profile(arr: np.ndarray, idx: int, delta: float) -> float:
    """在索引 idx + delta 处对数组线性插值。"""
    n = arr.size
    pos = float(idx) + float(delta)
    pos = min(max(pos, 0.0), n - 1.0)
    i0 = int(math.floor(pos))
    i1 = min(i0 + 1, n - 1)
    frac = pos - i0
    return float(arr[i0] * (1.0 - frac) + arr[i1] * frac)


def _pair_order_ok(a: CaliperEdge, b: CaliperEdge, pair_type: str) -> bool:
    """检查相邻两边沿搜索方向是否符合配对类型。"""
    if pair_type == PAIR_DARK_BAND:
        # 暗带：亮→暗（负）再 暗→亮（正）
        return a.contrast < 0.0 and b.contrast > 0.0
    # 亮带：暗→亮（正）再 亮→暗（负）
    return a.contrast > 0.0 and b.contrast < 0.0


def _build_pair(
    a: CaliperEdge,
    b: CaliperEdge,
    params: CaliperParams,
    length: float,
    start: Tuple[float, float],
    dx: float,
    dy: float,
) -> Optional[CaliperPair]:
    """校验配对类型、宽度范围、中心偏移并构造 CaliperPair。"""
    if not _pair_order_ok(a, b, params.pair_type):
        return None
    width = b.t - a.t
    if width <= 0.0:
        return None
    if width < params.min_width or width > params.max_width:
        return None
    center_t = (a.t + b.t) / 2.0
    center_offset = abs(center_t - length / 2.0)
    if params.max_center_offset > 0 and center_offset > params.max_center_offset:
        return None
    ratio = center_t / length if length > 0.0 else 0.0
    center_x = start[0] + dx * ratio
    center_y = start[1] + dy * ratio
    return CaliperPair(
        edge1=a,
        edge2=b,
        width=width,
        center_t=center_t,
        center_x=center_x,
        center_y=center_y,
        center_offset=center_offset,
    )


def detect_caliper_edges(
    img: np.ndarray,
    start: Tuple[float, float],
    end: Tuple[float, float],
    params: Optional[CaliperParams] = None,
) -> CaliperResult:
    """沿 start -> end 线段检测边缘。"""
    p = (params or CaliperParams()).normalized()
    result = CaliperResult(
        start=(float(start[0]), float(start[1])),
        end=(float(end[0]), float(end[1])),
        params=p,
    )

    gray = _to_gray_float(img)
    if gray is None or gray.size == 0:
        result.message = "无可用图像"
        return result

    positions, samples, length = _sample_profile(
        gray, result.start, result.end, p.width
    )
    result.positions = positions
    result.samples = samples
    result.length = length
    if length <= 1e-6 or samples.size < 3:
        result.message = "卡尺长度过短"
        return result

    smoothed = _gaussian_smooth(samples, p.smooth)
    # 中心差分，单位：灰度/像素
    gradient = np.gradient(smoothed, positions.astype(np.float64)).astype(np.float32)

    result.smoothed = smoothed
    result.gradient = gradient
    result.max_gradient = (
        float(np.max(np.abs(gradient))) if gradient.size else 0.0
    )

    count = samples.size
    span = int(p.span)
    start_i = max(1, span)
    end_i = min(count - 2, count - 1 - span)

    if start_i <= end_i:
        raw_diffs = (
            samples[start_i + span : end_i + span + 1]
            - samples[start_i - span : end_i - span + 1]
        )
        result.max_contrast = float(np.max(np.abs(raw_diffs)))
    else:
        result.max_contrast = 0.0
        result.message = "卡尺过短或对比跨度 k 过大"
        result.found = False
        return result

    step = float(positions[1] - positions[0])
    dx = result.end[0] - result.start[0]
    dy = result.end[1] - result.start[1]

    # 先收集全部局部极大值（两种极性、梯度与原始灰度差同号），不先做阈值过滤
    peaks: List[CaliperEdge] = []
    for i in range(start_i, end_i + 1):
        signed = float(gradient[i])
        if signed == 0.0:
            continue

        mag = abs(signed)
        left = abs(float(gradient[i - 1]))
        right = abs(float(gradient[i + 1]))
        # 局部极大值（平台取起点），用平滑梯度定位候选位置
        if not (mag > left and mag >= right):
            continue

        raw_contrast = float(samples[i + span] - samples[i - span])
        if signed > 0.0:
            if raw_contrast <= 0.0:
                continue
        else:
            if raw_contrast >= 0.0:
                continue

        # 抛物线亚像素插值（基于平滑梯度峰）
        denom = left - 2.0 * mag + right
        delta = 0.0
        peak = mag
        if abs(denom) > 1e-9:
            candidate_delta = 0.5 * (left - right) / denom
            if -1.0 < candidate_delta < 1.0:
                delta = candidate_delta
                peak = mag - 0.25 * (left - right) * delta
                if peak < mag:
                    peak = mag

        t = float(positions[i]) + delta * step
        t = min(max(t, 0.0), length)
        ratio = t / length if length > 0 else 0.0
        x = result.start[0] + dx * ratio
        y = result.start[1] + dy * ratio
        edge_gray = _interp_profile(samples, i, delta)
        signed_peak = math.copysign(peak, signed)

        peaks.append(
            CaliperEdge(
                index=0,
                t=t,
                x=x,
                y=y,
                gray=edge_gray,
                gradient=float(signed_peak),
                contrast=raw_contrast,
            )
        )

    if p.mode == MODE_PAIR:
        # 阈值过滤后，仅相邻候选边参与配对
        candidates = [edge for edge in peaks if edge.strength >= p.threshold]
        for idx, edge in enumerate(candidates, start=1):
            edge.index = idx

        pairs: List[CaliperPair] = []
        for a, b in zip(candidates, candidates[1:]):
            pair = _build_pair(a, b, p, length, result.start, dx, dy)
            if pair is not None:
                pairs.append(pair)
        result.candidates = candidates
        result.pairs = pairs

        # 未命中提示：在所有局部极大值中找满足配对约束的相邻边对，
        # 其可命中的最低阈值 = 两侧较弱边灰度差最大值（且中间不能有更高峰阻隔）。
        best_possible: Optional[float] = None
        mags = [edge.strength for edge in peaks]
        peak_count = len(peaks)
        for a_idx in range(peak_count):
            for b_idx in range(a_idx + 1, peak_count):
                if (
                    _build_pair(
                        peaks[a_idx],
                        peaks[b_idx],
                        p,
                        length,
                        result.start,
                        dx,
                        dy,
                    )
                    is None
                ):
                    continue
                weak = min(mags[a_idx], mags[b_idx])
                between_max = (
                    max(mags[a_idx + 1 : b_idx]) if b_idx > a_idx + 1 else 0.0
                )
                if weak <= between_max:
                    continue
                if best_possible is None or weak > best_possible:
                    best_possible = weak
        result.min_hit_threshold = best_possible

        if not pairs:
            result.selected = []
            result.selected_pair = None
            result.found = False
            result.message = "未找到符合条件的边缘对"
            return result

        best_pair = max(
            pairs, key=lambda pair: (pair.min_contrast, -pair.edge1.t)
        )
        result.selected_pair = best_pair
        result.selected = [best_pair.edge1, best_pair.edge2]
        result.found = True
        result.message = f"找到 {len(pairs)} 对候选边缘对"
        return result

    # 单边模式：按配置极性过滤
    want_bright_to_dark = p.polarity == POLARITY_BRIGHT_TO_DARK
    matched = [
        edge
        for edge in peaks
        if (edge.contrast < 0.0) == want_bright_to_dark
    ]
    best_matching_peak: Optional[float] = None
    for edge in matched:
        if best_matching_peak is None or edge.strength > best_matching_peak:
            best_matching_peak = edge.strength
    result.min_hit_threshold = best_matching_peak

    candidates = [edge for edge in matched if edge.strength >= p.threshold]
    for idx, edge in enumerate(candidates, start=1):
        edge.index = idx
    result.candidates = candidates

    if not candidates:
        result.selected = []
        result.found = False
        result.message = "未找到符合条件的边"
        return result

    if p.mode == MODE_FIRST:
        selected = [candidates[0]]
    elif p.mode == MODE_STRONGEST:
        selected = [max(candidates, key=lambda e: e.strength)]
    else:
        selected = list(candidates)

    result.selected = selected
    result.found = True
    result.message = f"找到 {len(candidates)} 条候选边"
    return result
