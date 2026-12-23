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

PAIR_SCORE_STRONGEST = "strongest"
PAIR_SCORE_NEAREST_CENTER = "nearest_center"
PAIR_SCORE_TARGET_WIDTH = "target_width"

VALID_MODES = (MODE_FIRST, MODE_STRONGEST, MODE_ALL, MODE_PAIR)
VALID_POLARITIES = (POLARITY_BRIGHT_TO_DARK, POLARITY_DARK_TO_BRIGHT)
VALID_PAIR_TYPES = (PAIR_BRIGHT_BAND, PAIR_DARK_BAND)
VALID_PAIR_SCORE_MODES = (
    PAIR_SCORE_STRONGEST,
    PAIR_SCORE_NEAREST_CENTER,
    PAIR_SCORE_TARGET_WIDTH,
)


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
    pair_score_mode: str = PAIR_SCORE_STRONGEST
    target_width: float = 20.0
    allow_nested_pairs: bool = True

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
        pair_score_mode = (
            self.pair_score_mode
            if self.pair_score_mode in VALID_PAIR_SCORE_MODES
            else PAIR_SCORE_STRONGEST
        )
        try:
            target_width = float(self.target_width)
            if not math.isfinite(target_width):
                target_width = 20.0
        except (TypeError, ValueError):
            target_width = 20.0
        target_width = min(1000.0, max(1.0, target_width))
        allow_nested_pairs = bool(self.allow_nested_pairs)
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
            pair_type=self.pair_type,
            min_width=self.min_width,
            max_width=self.max_width,
            max_center_offset=self.max_center_offset,
            pair_score_mode=self.pair_score_mode,
            target_width=self.target_width,
            allow_nested_pairs=self.allow_nested_pairs,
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

    # 使用 2D 网格一次性 cv2.remap 完成整个投影条带的双线性采样，替代逐行 Python 循环
    map_x = (base_xs[np.newaxis, :] + nx * offsets[:, np.newaxis]).astype(np.float32)
    map_y = (base_ys[np.newaxis, :] + ny * offsets[:, np.newaxis]).astype(np.float32)
    strip = cv2.remap(
        gray,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    in_bounds = (
        (map_x >= 0.0)
        & (map_x <= float(w - 1))
        & (map_y >= 0.0)
        & (map_y <= float(h - 1))
    )
    if bool(np.all(in_bounds)):
        samples = strip.mean(axis=0, dtype=np.float64).astype(np.float32)
    else:
        # 条带靠近图像边缘时，仅对图像内部有效采样行求均值，避免边界像素被重复加权
        valid_counts = np.sum(in_bounds, axis=0)
        valid_sums = np.sum(
            np.where(in_bounds, strip.astype(np.float64), 0.0), axis=0
        )
        fallback = strip.mean(axis=0, dtype=np.float64)
        samples = np.where(
            valid_counts > 0,
            valid_sums / np.maximum(valid_counts, 1),
            fallback,
        ).astype(np.float32)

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


def _select_best_pair(
    pairs: List[CaliperPair], params: CaliperParams
) -> CaliperPair:
    """按配置的评分模式从候选边缘对中选择最优配对。"""
    if params.pair_score_mode == PAIR_SCORE_NEAREST_CENTER:
        return max(
            pairs,
            key=lambda pair: (-pair.center_offset, pair.min_contrast, -pair.edge1.t),
        )
    if params.pair_score_mode == PAIR_SCORE_TARGET_WIDTH:
        target = float(params.target_width)
        return max(
            pairs,
            key=lambda pair: (
                -abs(pair.width - target),
                pair.min_contrast,
                -pair.center_offset,
                -pair.edge1.t,
            ),
        )
    return max(pairs, key=lambda pair: (pair.min_contrast, -pair.edge1.t))


def _extract_signed_peaks(
    positions: np.ndarray,
    samples: np.ndarray,
    gradient: np.ndarray,
    start_i: int,
    end_i: int,
    span: int,
    step: float,
    length: float,
    start: Tuple[float, float],
    dx: float,
    dy: float,
) -> List[CaliperEdge]:
    """按带符号梯度分别提取上升沿与下降沿局部极大值，支持平顶居中与异号隔离亚像素。"""
    peaks: List[CaliperEdge] = []
    grad64 = gradient.astype(np.float64)

    for sign in (1.0, -1.0):
        g = sign * grad64
        i = start_i
        while i <= end_i:
            val = float(g[i])
            if val <= 0.0:
                i += 1
                continue

            # 合并连续平顶（避免浮点微小误差导致 1px 跳变或宽斜坡偏向左端）
            tol = 1e-6 * max(1.0, val)
            p_start = i
            p_end = i
            while p_end + 1 <= end_i and abs(float(g[p_end + 1]) - val) <= tol:
                p_end += 1
            i = p_end + 1

            left_val = float(g[p_start - 1])
            right_val = float(g[p_end + 1])
            if not (val > left_val and val > right_val):
                continue

            # 单点峰用同号邻点做抛物线亚像素（异号邻点截断为 0，避免窄线反向梯度拉偏）；
            # 多点平顶直接定位在平台几何中心。
            if p_start == p_end:
                l_pos = max(0.0, left_val)
                r_pos = max(0.0, right_val)
                denom = l_pos - 2.0 * val + r_pos
                delta = 0.0
                peak = val
                if abs(denom) > 1e-9:
                    candidate_delta = 0.5 * (l_pos - r_pos) / denom
                    if -1.0 < candidate_delta < 1.0:
                        delta = candidate_delta
                        peak = val - 0.25 * (l_pos - r_pos) * delta
                        if peak < val:
                            peak = val
                center_idx = float(p_start) + delta
                raw_contrast = float(samples[p_start + span] - samples[p_start - span])
            else:
                center_idx = 0.5 * (p_start + p_end)
                peak = val
                mid_low = (p_start + p_end) // 2
                mid_high = (p_start + p_end + 1) // 2
                c_low = float(samples[mid_low + span] - samples[mid_low - span])
                c_high = float(samples[mid_high + span] - samples[mid_high - span])
                raw_contrast = 0.5 * (c_low + c_high)

            if sign * raw_contrast <= 0.0:
                continue

            base_idx = int(math.floor(center_idx))
            frac = center_idx - base_idx
            t = float(positions[base_idx]) + frac * step
            t = min(max(t, 0.0), length)
            ratio = t / length if length > 0.0 else 0.0
            x = start[0] + dx * ratio
            y = start[1] + dy * ratio
            edge_gray = _interp_profile(samples, base_idx, frac)
            signed_peak = math.copysign(peak, sign)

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

    peaks.sort(key=lambda edge: edge.t)
    return peaks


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

    # 按带符号梯度收集全部局部极大值（支持平顶居中与窄线异号隔离），不先做阈值过滤
    peaks = _extract_signed_peaks(
        positions=positions,
        samples=samples,
        gradient=gradient,
        start_i=start_i,
        end_i=end_i,
        span=span,
        step=step,
        length=length,
        start=result.start,
        dx=dx,
        dy=dy,
    )

    if p.mode == MODE_PAIR:
        candidates = [edge for edge in peaks if edge.strength >= p.threshold]
        for idx, edge in enumerate(candidates, start=1):
            edge.index = idx

        pairs: List[CaliperPair] = []
        if p.allow_nested_pairs:
            # 允许跨中间杂边组合配对，避免带内反光或微纹理打断真实边界配对
            cand_count = len(candidates)
            for a_idx in range(cand_count):
                for b_idx in range(a_idx + 1, cand_count):
                    pair = _build_pair(
                        candidates[a_idx],
                        candidates[b_idx],
                        p,
                        length,
                        result.start,
                        dx,
                        dy,
                    )
                    if pair is not None:
                        pairs.append(pair)
        else:
            for a, b in zip(candidates, candidates[1:]):
                pair = _build_pair(a, b, p, length, result.start, dx, dy)
                if pair is not None:
                    pairs.append(pair)
        result.candidates = candidates
        result.pairs = pairs

        # 未命中提示：在所有局部极大值中找满足配对约束的边对，
        # 其可命中的最低阈值 = 两侧较弱边灰度差最大值（严格相邻模式还需中间无更高峰阻隔）。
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
                if not p.allow_nested_pairs:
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

        best_pair = _select_best_pair(pairs, p)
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
