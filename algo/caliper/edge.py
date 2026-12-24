# -*- coding: utf-8 -*-
"""1D 卡尺（Caliper）任意角度亚像素边缘检测核心算法，支持多条带分区采样，不依赖 Qt。

约定：
- 沿线段起点 -> 终点方向采样；``width`` 为垂直搜索方向的投影条带总宽度（像素）。
- ``sample_count`` 将 ``width`` 条采样行沿法向均分为多个互不重叠的子条带，每个子条带独立
  投影、找边或配对，适合检测倾斜边、弧边或存在局部反光/缺口的边缘。
- ``smooth`` 为 1D 高斯核点数（奇数，1=不平滑），仅用于稳定梯度峰定位与抛物线亚像素。
- 阈值口径为原始灰度差：``span=k`` 时比较未平滑剖面 ``s[i+k] - s[i-k]``。
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .types import (
    CaliperEdge,
    CaliperMode,
    CaliperPair,
    CaliperParams,
    CaliperPolarity,
    CaliperResult,
    CaliperStripResult,
    PairBandType,
    PairScoreMode,
)


def _to_gray_float(img: np.ndarray) -> Optional[np.ndarray]:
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


def _sample_strip_matrix(
    gray: np.ndarray,
    start: Tuple[float, float],
    end: Tuple[float, float],
    width: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, Tuple[float, float]]:
    """一次性向量化 cv2.remap 采样整个投影条带矩阵，返回各行灰度与边界掩码。"""
    h, w = gray.shape[:2]
    sx, sy = float(start[0]), float(start[1])
    ex, ey = float(end[0]), float(end[1])
    dx, dy = ex - sx, ey - sy
    length = math.hypot(dx, dy)
    if length < 1e-6:
        empty = np.zeros(0, dtype=np.float32)
        return (
            empty,
            np.zeros((0, 0), dtype=np.float32),
            np.zeros((0, 0), dtype=bool),
            np.zeros(0, dtype=np.float64),
            0.0,
            (0.0, 0.0),
        )

    count = max(2, int(round(length)) + 1)
    positions = np.linspace(0.0, length, count, dtype=np.float32)
    base_xs = np.linspace(sx, ex, count, dtype=np.float64)
    base_ys = np.linspace(sy, ey, count, dtype=np.float64)

    width = max(1, int(width))
    if width == 1:
        offsets = np.array([0.0], dtype=np.float64)
    else:
        offsets = np.linspace(-(width - 1) / 2.0, (width - 1) / 2.0, width, dtype=np.float64)

    # 垂直于搜索方向的单位法向量
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux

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
    return positions, strip, in_bounds, offsets, float(length), (nx, ny)


def _reduce_strip_profile(strip_slice: np.ndarray, in_bounds_slice: np.ndarray) -> np.ndarray:
    """对子条带内位于图像边界之内的有效行按列求均值，避免边界像素被重复加权。"""
    if bool(np.all(in_bounds_slice)):
        return strip_slice.mean(axis=0, dtype=np.float64).astype(np.float32)
    valid_counts = np.sum(in_bounds_slice, axis=0)
    valid_sums = np.sum(
        np.where(in_bounds_slice, strip_slice.astype(np.float64), 0.0), axis=0
    )
    fallback = strip_slice.mean(axis=0, dtype=np.float64)
    return np.where(
        valid_counts > 0,
        valid_sums / np.maximum(valid_counts, 1),
        fallback,
    ).astype(np.float32)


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


def _pair_order_ok(a: CaliperEdge, b: CaliperEdge, pair_type: PairBandType) -> bool:
    """检查相邻两边沿搜索方向是否符合配对类型。"""
    if pair_type is PairBandType.DARK_BAND:
        return a.contrast < 0.0 and b.contrast > 0.0
    return a.contrast > 0.0 and b.contrast < 0.0


def _build_pair(
    a: CaliperEdge,
    b: CaliperEdge,
    params: CaliperParams,
    length: float,
    start: Tuple[float, float],
    dx: float,
    dy: float,
    strip_index: int,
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
        strip_index=strip_index,
    )


def _select_best_pair(pairs: List[CaliperPair], params: CaliperParams) -> CaliperPair:
    """按配置的评分模式从候选边缘对中选择最优配对。"""
    if params.pair_score_mode is PairScoreMode.NEAREST_CENTER:
        return max(
            pairs,
            key=lambda pair: (-pair.center_offset, pair.min_contrast, -pair.edge1.t),
        )
    if params.pair_score_mode is PairScoreMode.TARGET_WIDTH:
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
    strip_index: int,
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
                    strip_index=strip_index,
                )
            )

    peaks.sort(key=lambda edge: edge.t)
    return peaks


def _detect_single_strip(
    positions: np.ndarray,
    samples: np.ndarray,
    length: float,
    strip_start: Tuple[float, float],
    strip_end: Tuple[float, float],
    params: CaliperParams,
    strip_index: int,
    row_start: int,
    row_stop: int,
    offset_start: float,
    offset_stop: float,
    center_offset: float,
    start_i: int,
    end_i: int,
    step: float,
) -> CaliperStripResult:
    """在单个子条带的 1D 剖面上执行平滑、峰提取与单边/边缘对选择。"""
    smoothed = _gaussian_smooth(samples, params.smooth)
    gradient = np.gradient(smoothed, positions.astype(np.float64)).astype(np.float32)
    max_gradient = float(np.max(np.abs(gradient))) if gradient.size else 0.0

    span = int(params.span)
    raw_diffs = (
        samples[start_i + span : end_i + span + 1]
        - samples[start_i - span : end_i - span + 1]
    )
    max_contrast = float(np.max(np.abs(raw_diffs))) if raw_diffs.size else 0.0

    dx = strip_end[0] - strip_start[0]
    dy = strip_end[1] - strip_start[1]

    peaks = _extract_signed_peaks(
        positions=positions,
        samples=samples,
        gradient=gradient,
        start_i=start_i,
        end_i=end_i,
        span=span,
        step=step,
        length=length,
        start=strip_start,
        dx=dx,
        dy=dy,
        strip_index=strip_index,
    )

    strip_res = CaliperStripResult(
        strip_index=strip_index,
        row_start=row_start,
        row_stop=row_stop,
        offset_start=offset_start,
        offset_stop=offset_stop,
        center_offset=center_offset,
        start=strip_start,
        end=strip_end,
        samples=samples,
        smoothed=smoothed,
        gradient=gradient,
        max_gradient=max_gradient,
        max_contrast=max_contrast,
    )

    if params.mode is CaliperMode.PAIR:
        candidates = [edge for edge in peaks if edge.strength >= params.threshold]
        for idx, edge in enumerate(candidates, start=1):
            edge.index = idx

        pairs: List[CaliperPair] = []
        if params.allow_nested_pairs:
            cand_count = len(candidates)
            for a_idx in range(cand_count):
                for b_idx in range(a_idx + 1, cand_count):
                    pair = _build_pair(
                        candidates[a_idx],
                        candidates[b_idx],
                        params,
                        length,
                        strip_start,
                        dx,
                        dy,
                        strip_index,
                    )
                    if pair is not None:
                        pairs.append(pair)
        else:
            for a, b in zip(candidates, candidates[1:]):
                pair = _build_pair(a, b, params, length, strip_start, dx, dy, strip_index)
                if pair is not None:
                    pairs.append(pair)

        strip_res.candidates = candidates
        strip_res.pairs = pairs

        best_possible: Optional[float] = None
        mags = [edge.strength for edge in peaks]
        peak_count = len(peaks)
        for a_idx in range(peak_count):
            for b_idx in range(a_idx + 1, peak_count):
                if (
                    _build_pair(
                        peaks[a_idx],
                        peaks[b_idx],
                        params,
                        length,
                        strip_start,
                        dx,
                        dy,
                        strip_index,
                    )
                    is None
                ):
                    continue
                weak = min(mags[a_idx], mags[b_idx])
                if not params.allow_nested_pairs:
                    between_max = (
                        max(mags[a_idx + 1 : b_idx]) if b_idx > a_idx + 1 else 0.0
                    )
                    if weak <= between_max:
                        continue
                if best_possible is None or weak > best_possible:
                    best_possible = weak
        strip_res.min_hit_threshold = best_possible

        if not pairs:
            strip_res.found = False
            strip_res.message = "未找到符合条件的边缘对"
            return strip_res

        best_pair = _select_best_pair(pairs, params)
        strip_res.selected_pair = best_pair
        strip_res.selected = [best_pair.edge1, best_pair.edge2]
        strip_res.found = True
        strip_res.message = f"找到 {len(pairs)} 对候选边缘对"
        return strip_res

    # 单边模式：按配置极性过滤
    want_bright_to_dark = params.polarity is CaliperPolarity.BRIGHT_TO_DARK
    matched = [edge for edge in peaks if (edge.contrast < 0.0) == want_bright_to_dark]
    best_matching_peak: Optional[float] = None
    for edge in matched:
        if best_matching_peak is None or edge.strength > best_matching_peak:
            best_matching_peak = edge.strength
    strip_res.min_hit_threshold = best_matching_peak

    candidates = [edge for edge in matched if edge.strength >= params.threshold]
    for idx, edge in enumerate(candidates, start=1):
        edge.index = idx
    strip_res.candidates = candidates

    if not candidates:
        strip_res.found = False
        strip_res.message = "未找到符合条件的边"
        return strip_res

    if params.mode is CaliperMode.FIRST:
        selected = [candidates[0]]
    elif params.mode is CaliperMode.STRONGEST:
        selected = [max(candidates, key=lambda e: e.strength)]
    else:
        selected = list(candidates)

    strip_res.selected = selected
    strip_res.found = True
    strip_res.message = f"找到 {len(candidates)} 条候选边"
    return strip_res


def detect_caliper_edges(
    img: np.ndarray,
    start: Tuple[float, float],
    end: Tuple[float, float],
    params: Optional[CaliperParams] = None,
) -> CaliperResult:
    """沿 ``start -> end`` 线段执行 1D 亚像素卡尺检测，支持多条带分区采样。"""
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

    positions, strip_matrix, in_bounds, offsets, length, (nx, ny) = _sample_strip_matrix(
        gray, result.start, result.end, p.width
    )
    result.positions = positions
    result.length = length
    if length <= 1e-6 or positions.size < 3:
        result.message = "卡尺长度过短"
        return result

    full_samples = _reduce_strip_profile(strip_matrix, in_bounds)
    full_smoothed = _gaussian_smooth(full_samples, p.smooth)
    full_gradient = np.gradient(full_smoothed, positions.astype(np.float64)).astype(np.float32)
    result.samples = full_samples
    result.smoothed = full_smoothed
    result.gradient = full_gradient

    count = positions.size
    span = int(p.span)
    start_i = max(1, span)
    end_i = min(count - 2, count - 1 - span)
    if start_i > end_i:
        result.max_gradient = float(np.max(np.abs(full_gradient))) if full_gradient.size else 0.0
        result.max_contrast = 0.0
        result.message = "卡尺过短或对比跨度 k 过大"
        result.found = False
        return result

    step = float(positions[1] - positions[0])
    sample_count = p.sample_count
    base_rows, remainder = divmod(p.width, sample_count)
    half_width = p.width / 2.0

    strips: List[CaliperStripResult] = []
    row_cursor = 0
    for strip_index in range(sample_count):
        row_stop = row_cursor + base_rows + (1 if strip_index < remainder else 0)
        offset_start = -half_width + row_cursor
        offset_stop = -half_width + row_stop
        center_offset = float(np.mean(offsets[row_cursor:row_stop]))
        sub_start = (
            result.start[0] + nx * center_offset,
            result.start[1] + ny * center_offset,
        )
        sub_end = (
            result.end[0] + nx * center_offset,
            result.end[1] + ny * center_offset,
        )
        sub_samples = (
            full_samples
            if sample_count == 1
            else _reduce_strip_profile(
                strip_matrix[row_cursor:row_stop, :],
                in_bounds[row_cursor:row_stop, :],
            )
        )
        strip_res = _detect_single_strip(
            positions=positions,
            samples=sub_samples,
            length=length,
            strip_start=sub_start,
            strip_end=sub_end,
            params=p,
            strip_index=strip_index,
            row_start=row_cursor,
            row_stop=row_stop,
            offset_start=offset_start,
            offset_stop=offset_stop,
            center_offset=center_offset,
            start_i=start_i,
            end_i=end_i,
            step=step,
        )
        strips.append(strip_res)
        row_cursor = row_stop

    result.strips = strips
    if sample_count == 1:
        only = strips[0]
        result.samples = only.samples
        result.smoothed = only.smoothed
        result.gradient = only.gradient
        result.candidates = only.candidates
        result.selected = only.selected
        result.pairs = only.pairs
        result.selected_pair = only.selected_pair
        result.found = only.found
        result.message = only.message
        result.max_gradient = only.max_gradient
        result.max_contrast = only.max_contrast
        result.min_hit_threshold = only.min_hit_threshold
        return result

    # 多条带分区汇总
    result.candidates = [edge for strip in strips for edge in strip.candidates]
    result.selected = [edge for strip in strips for edge in strip.selected]
    result.max_gradient = max((strip.max_gradient for strip in strips), default=0.0)
    result.max_contrast = max((strip.max_contrast for strip in strips), default=0.0)
    hit_thresholds = [
        strip.min_hit_threshold
        for strip in strips
        if strip.min_hit_threshold is not None
    ]
    result.min_hit_threshold = max(hit_thresholds) if hit_thresholds else None

    if p.mode is CaliperMode.PAIR:
        result.pairs = [
            strip.selected_pair for strip in strips if strip.selected_pair is not None
        ]
        result.selected_pair = result.pairs[0] if result.pairs else None
        result.found = len(result.pairs) > 0
        if result.found:
            result.message = f"分区命中 {result.found_sample_count}/{sample_count} 组边缘对"
        else:
            result.message = "未找到符合条件的边缘对"
    else:
        result.found = result.found_sample_count > 0
        if result.found:
            result.message = (
                f"分区命中 {result.found_sample_count}/{sample_count}（找到 {len(result.selected)} 条边）"
            )
        else:
            result.message = "未找到符合条件的边"
    return result
