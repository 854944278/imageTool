# -*- coding: utf-8 -*-
"""YOLO26 后处理模块：结果解析（Detect / Segment / OBB）、精确坐标还原与同类框交集合并。"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .types import (
    ImageTransform,
    YoloBox,
    YoloDetection,
    YoloObb,
    YoloPoint,
    YoloSegment,
    YoloTask,
)


def xywhr_to_corners(
    cx: float,
    cy: float,
    width: float,
    height: float,
    angle_rad: float,
) -> Tuple[YoloPoint, YoloPoint, YoloPoint, YoloPoint]:
    """按 Ultralytics ``ops.xywhr2xyxyxyxy`` 约定将 ``(cx, cy, w, h, rad)`` 展开为 4 个顺次角点。"""
    cx_f = float(cx)
    cy_f = float(cy)
    cos_v = math.cos(float(angle_rad))
    sin_v = math.sin(float(angle_rad))
    v1_x = float(width) * 0.5 * cos_v
    v1_y = float(width) * 0.5 * sin_v
    v2_x = -float(height) * 0.5 * sin_v
    v2_y = float(height) * 0.5 * cos_v
    return (
        YoloPoint(cx_f + v1_x + v2_x, cy_f + v1_y + v2_y),
        YoloPoint(cx_f + v1_x - v2_x, cy_f + v1_y - v2_y),
        YoloPoint(cx_f - v1_x - v2_x, cy_f - v1_y - v2_y),
        YoloPoint(cx_f - v1_x + v2_x, cy_f - v1_y + v2_y),
    )


def corners_to_xywhr(
    corners: Sequence[YoloPoint],
) -> Tuple[float, float, float, float, float]:
    """由按 ``xywhr_to_corners`` 顺序排列的 4 个角点精确还原 ``(cx, cy, width, height, angle_rad)``。"""
    if len(corners) != 4:
        raise ValueError("corners must contain exactly 4 points.")
    p0, p1, p2, p3 = corners
    cx = (p0.x + p1.x + p2.x + p3.x) * 0.25
    cy = (p0.y + p1.y + p2.y + p3.y) * 0.25
    # p0 = c + v1 + v2, p1 = c + v1 - v2, p2 = c - v1 - v2, p3 = c - v1 + v2
    # 因此 (p0 + p1)/2 - (p2 + p3)/2 = 2 * v1，(p0 + p3)/2 - (p1 + p2)/2 = 2 * v2。
    vec1_x = (p0.x + p1.x - p2.x - p3.x) * 0.5
    vec1_y = (p0.y + p1.y - p2.y - p3.y) * 0.5
    vec2_x = (p0.x + p3.x - p1.x - p2.x) * 0.5
    vec2_y = (p0.y + p3.y - p1.y - p2.y) * 0.5
    width = math.hypot(vec1_x, vec1_y)
    height = math.hypot(vec2_x, vec2_y)
    angle_rad = math.atan2(vec1_y, vec1_x)
    return float(cx), float(cy), float(width), float(height), float(angle_rad)


def bounding_box_from_points(points: Sequence[YoloPoint]) -> YoloBox:
    """计算一组二维点的外接轴对齐矩形框。"""
    if not points:
        return YoloBox(0.0, 0.0, 0.0, 0.0)
    xs = [point.x for point in points]
    ys = [point.y for point in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    return YoloBox(
        x=float(min_x),
        y=float(min_y),
        width=max(0.0, float(max_x - min_x)),
        height=max(0.0, float(max_y - min_y)),
    )


def restore_box(box: YoloBox, transform: ImageTransform, clip: bool = True) -> YoloBox:
    """将 ``YoloBox`` 从预处理画布坐标精确还原到本次输入图坐标。"""
    if not isinstance(box, YoloBox) or not isinstance(transform, ImageTransform):
        raise TypeError("box/transform must be YoloBox/ImageTransform.")

    x1 = (box.x - transform.pad_left) / transform.scale_x
    y1 = (box.y - transform.pad_top) / transform.scale_y
    x2 = (box.x + box.width - transform.pad_left) / transform.scale_x
    y2 = (box.y + box.height - transform.pad_top) / transform.scale_y
    if clip:
        x1 = max(0.0, min(x1, float(transform.original_width)))
        x2 = max(0.0, min(x2, float(transform.original_width)))
        y1 = max(0.0, min(y1, float(transform.original_height)))
        y2 = max(0.0, min(y2, float(transform.original_height)))
    return YoloBox(
        x=float(x1),
        y=float(y1),
        width=max(0.0, float(x2 - x1)),
        height=max(0.0, float(y2 - y1)),
    )


def restore_boxes(
    boxes: Iterable[YoloBox],
    transform: ImageTransform,
    clip: bool = True,
) -> List[YoloBox]:
    """批量还原 ``YoloBox`` 列表。"""
    return [restore_box(box, transform, clip=clip) for box in boxes]


def _to_point(point) -> YoloPoint:
    if isinstance(point, YoloPoint):
        return point
    return YoloPoint(float(point[0]), float(point[1]))


def restore_polygon(
    points: Iterable,
    transform: ImageTransform,
    clip: bool = True,
) -> List[YoloPoint]:
    """将 Nx2 数组、坐标序列或 ``YoloPoint`` 列表还原至本次输入图坐标系。"""
    if not isinstance(transform, ImageTransform):
        raise TypeError("transform must be ImageTransform.")
    restored: List[YoloPoint] = []
    for point in points:
        pt = _to_point(point)
        x = (pt.x - transform.pad_left) / transform.scale_x
        y = (pt.y - transform.pad_top) / transform.scale_y
        if clip:
            x = max(0.0, min(x, float(transform.original_width)))
            y = max(0.0, min(y, float(transform.original_height)))
        restored.append(YoloPoint(float(x), float(y)))
    return restored


def restore_obb_corners(
    corners: Iterable,
    transform: ImageTransform,
    clip: bool = False,
) -> Tuple[YoloPoint, YoloPoint, YoloPoint, YoloPoint]:
    """将 OBB 的 4 个顺次角点还原至输入图坐标系，默认不强裁切以保持旋转边角度准确。"""
    points = restore_polygon(corners, transform, clip=clip)
    if len(points) != 4:
        raise ValueError(f"OBB corners must contain 4 points, got {len(points)}.")
    return (points[0], points[1], points[2], points[3])


def _resolve_label(names, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def _to_python_list(value) -> list:
    if value is None:
        return []
    if callable(getattr(value, "cpu", None)):
        value = value.cpu()
    if callable(getattr(value, "numpy", None)):
        value = value.numpy()
    if callable(getattr(value, "tolist", None)):
        return value.tolist()
    return list(value)


def _parse_obb_items(
    result,
    names,
    transform: Optional[ImageTransform],
    clip_obb_corners: bool,
) -> List[YoloObb]:
    obb = getattr(result, "obb", None)
    if obb is None:
        return []

    xywhr_rows = _to_python_list(getattr(obb, "xywhr", None))
    corners_rows = _to_python_list(getattr(obb, "xyxyxyxy", None))
    conf_rows = _to_python_list(getattr(obb, "conf", None))
    cls_rows = _to_python_list(getattr(obb, "cls", None))
    count = max(len(xywhr_rows), len(corners_rows))

    obbs: List[YoloObb] = []
    for index in range(count):
        xywhr = xywhr_rows[index] if index < len(xywhr_rows) else None
        raw_corners = corners_rows[index] if index < len(corners_rows) else None

        pre_corners: Optional[Tuple[YoloPoint, YoloPoint, YoloPoint, YoloPoint]] = None
        if raw_corners is not None and len(raw_corners) >= 4:
            pts = [_to_point(raw_corners[i]) for i in range(4)]
            pre_corners = (pts[0], pts[1], pts[2], pts[3])
        elif xywhr is not None and len(xywhr) >= 5:
            pre_corners = xywhr_to_corners(xywhr[0], xywhr[1], xywhr[2], xywhr[3], xywhr[4])
        if pre_corners is None:
            continue

        confidence = float(conf_rows[index]) if index < len(conf_rows) else 0.0
        class_id = int(round(float(cls_rows[index]))) if index < len(cls_rows) else 0
        label = _resolve_label(names, class_id)

        if transform is not None:
            # 先用未裁剪角点还原旋转框中心/宽高/角度，防止边界裁切扭曲旋转几何。
            unclipped_corners = restore_obb_corners(pre_corners, transform, clip=False)
            cx, cy, width, height, angle_rad = corners_to_xywhr(unclipped_corners)
            corners = (
                restore_obb_corners(pre_corners, transform, clip=True)
                if clip_obb_corners
                else unclipped_corners
            )
            saved_pre_corners = pre_corners
        else:
            corners = pre_corners
            if xywhr is not None and len(xywhr) >= 5:
                cx, cy, width, height, angle_rad = (
                    float(xywhr[0]),
                    float(xywhr[1]),
                    float(xywhr[2]),
                    float(xywhr[3]),
                    float(xywhr[4]),
                )
            else:
                cx, cy, width, height, angle_rad = corners_to_xywhr(corners)
            saved_pre_corners = pre_corners

        box = bounding_box_from_points(corners)
        obbs.append(
            YoloObb(
                label=label,
                class_id=class_id,
                confidence=confidence,
                cx=cx,
                cy=cy,
                width=width,
                height=height,
                angle_rad=angle_rad,
                corners=corners,
                box=box,
                preprocessed_corners=saved_pre_corners,
            )
        )
    return obbs


def parse_result(
    result,
    transform: Optional[ImageTransform] = None,
    task: YoloTask = YoloTask.DETECT,
    include_segments: bool = True,
    clip_boxes: bool = True,
    clip_obb_corners: bool = False,
) -> Tuple[List[YoloDetection], List[YoloSegment], List[YoloObb]]:
    """将后端单图结果解析为 ``(detections, segments, obbs)`` 三个强类型列表。

    兼容原生 ONNX Runtime 后端结果对象与 Ultralytics ``Result`` 对象。
    """
    if result is None:
        raise ValueError("backend returned no result object.")
    if transform is not None and not isinstance(transform, ImageTransform):
        raise TypeError("transform must be ImageTransform.")
    if not isinstance(task, YoloTask):
        raise TypeError("task must be YoloTask.")

    result = result.cpu() if callable(getattr(result, "cpu", None)) else result
    names = getattr(result, "names", {})

    if task is YoloTask.OBB:
        obbs = _parse_obb_items(result, names, transform, clip_obb_corners=clip_obb_corners)
        return [], [], obbs

    boxes = getattr(result, "boxes", None)
    detections: List[YoloDetection] = []
    segments: List[YoloSegment] = []

    for item in boxes if boxes is not None else []:
        values = np.asarray(item.xyxy).reshape(-1)
        if values.size != 4:
            raise ValueError("invalid backend box shape.")
        x1, y1, x2, y2 = map(float, values)
        pre_box = YoloBox(x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1))
        box = restore_box(pre_box, transform, clip=clip_boxes) if transform is not None else pre_box
        class_id = int(round(float(np.asarray(item.cls).reshape(-1)[0])))
        confidence = float(np.asarray(item.conf).reshape(-1)[0])
        label = _resolve_label(names, class_id)
        detections.append(YoloDetection(label, class_id, confidence, box, pre_box))

    if include_segments:
        masks = getattr(result, "masks", None)
        polygons = getattr(masks, "xy", None) if masks is not None else None
        if polygons is not None:
            if len(polygons) != len(detections):
                raise ValueError("backend polygon/box count mismatch.")
            for detection, polygon in zip(detections, polygons):
                pre_points = [_to_point(pt) for pt in polygon]
                points = (
                    restore_polygon(pre_points, transform, clip=clip_boxes)
                    if transform is not None
                    else list(pre_points)
                )
                segments.append(
                    YoloSegment(
                        label=detection.label,
                        class_id=detection.class_id,
                        confidence=detection.confidence,
                        box=detection.box,
                        polygon=points,
                        preprocessed_box=detection.preprocessed_box,
                        preprocessed_polygon=pre_points,
                    )
                )

    return detections, segments, []


def merge_same_label_intersections(
    detections: Iterable[YoloDetection],
) -> List[YoloDetection]:
    """按置信度降序将相同类别且存在正面积交集的检测框贪心合并为交集框。

    注意：该规则不是 NMS 或并集，仅作用于普通轴对齐检测框，不修改原始对象也不合并分割轮廓。
    """
    merged: List[YoloDetection] = []
    for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
        box = detection.box
        norm_label = detection.label.strip().lower()
        for index, target in enumerate(merged):
            if target.label.strip().lower() != norm_label:
                continue
            other = target.box
            x1 = max(box.x, other.x)
            y1 = max(box.y, other.y)
            x2 = min(box.x + box.width, other.x + other.width)
            y2 = min(box.y + box.height, other.y + other.height)
            if x2 <= x1 or y2 <= y1:
                continue
            merged[index] = replace(
                target,
                box=YoloBox(x1, y1, x2 - x1, y2 - y1),
                merged_count=target.merged_count + detection.merged_count,
            )
            break
        else:
            merged.append(detection)
    return merged
