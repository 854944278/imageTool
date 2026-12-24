# -*- coding: utf-8 -*-
"""检测、分割、旋转框（OBB）示例共用的结果绘图、文件保存与可选预览。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from algo.yolo26 import YoloResult


def _display_label(label: str, class_id: int) -> str:
    """OpenCV 内置字体无法渲染中文类别时回退显示 class_id，JSON 中仍保留完整名称。"""
    return label if label.isascii() else f"class_{class_id}"


def save_and_show(
    image: np.ndarray,
    result: YoloResult,
    source_path: Path,
    output_dir: Path,
    show_window: bool = False,
) -> Tuple[Path, Path]:
    """在输入图副本上绘制检测框、分割轮廓与 OBB 旋转框，保存 PNG/JSON 并可选弹窗预览。"""
    original = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    annotated = original.copy()
    palette = [(0, 200, 0), (0, 180, 255), (255, 160, 0), (200, 0, 200)]

    # 1. 绘制分割多边形半透明填充与轮廓
    for index, segment in enumerate(result.segments):
        if len(segment.polygon) < 3:
            continue
        points = np.rint([[p.x, p.y] for p in segment.polygon]).astype(np.int32).reshape(-1, 1, 2)
        color = palette[index % len(palette)]
        layer = annotated.copy()
        cv2.fillPoly(layer, [points], color)
        annotated = cv2.addWeighted(layer, 0.3, annotated, 0.7, 0)
        cv2.polylines(annotated, [points], True, color, 2, cv2.LINE_AA)

    # 2. 绘制轴对齐检测框
    for index, detection in enumerate(result.detections):
        box = detection.box
        start = (int(round(box.x)), int(round(box.y)))
        end = (int(round(box.x + box.width)), int(round(box.y + box.height)))
        color = palette[index % len(palette)]
        cv2.rectangle(annotated, start, end, color, 2)
        tag = f"{_display_label(detection.label, detection.class_id)} {detection.confidence:.3f}"
        cv2.putText(
            annotated,
            tag,
            (max(0, start[0]), max(15, start[1] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    # 3. 绘制 OBB 旋转框四角点与中心点
    for index, obb in enumerate(result.obbs):
        pts = np.rint([[p.x, p.y] for p in obb.corners]).astype(np.int32).reshape(-1, 1, 2)
        color = palette[index % len(palette)]
        cv2.polylines(annotated, [pts], True, color, 2, cv2.LINE_AA)
        center = (int(round(obb.cx)), int(round(obb.cy)))
        cv2.circle(annotated, center, 3, color, -1, cv2.LINE_AA)
        tag = f"{_display_label(obb.label, obb.class_id)} {obb.confidence:.3f} {obb.angle_deg:.1f}deg"
        cv2.putText(
            annotated,
            tag,
            (max(0, int(round(obb.box.x))), max(15, int(round(obb.box.y)) - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = 0
    while True:
        stem = source_path.stem + "_result" + (f"_{suffix}" if suffix else "")
        image_out = output_dir / (stem + ".png")
        json_out = output_dir / (stem + ".json")
        if not image_out.exists() and not json_out.exists():
            break
        suffix += 1

    ok, png = cv2.imencode(".png", annotated)
    if not ok:
        raise RuntimeError("Could not encode annotated result image.")
    png.tofile(str(image_out))
    json_out.write_text(
        json.dumps({"source_image": str(source_path), "result": result.to_dict()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"Task={result.task.value}, detections={len(result.detections)}, "
        f"segments={len(result.segments)}, obbs={len(result.obbs)}, "
        f"timing={result.timing}"
    )
    print(f"Annotated image: {image_out.resolve()}")
    print(f"Result JSON: {json_out.resolve()}")

    if show_window:
        scale = min(1.0, 1400.0 / (original.shape[1] * 2), 760.0 / original.shape[0])
        size = (max(1, round(original.shape[1] * scale)), max(1, round(original.shape[0] * scale)))
        preview = np.hstack((cv2.resize(original, size), cv2.resize(annotated, size)))
        preview = cv2.copyMakeBorder(preview, 35, 0, 0, 0, cv2.BORDER_CONSTANT, value=(35, 35, 35))
        cv2.putText(preview, "Original", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        summary = f"det:{len(result.detections)} seg:{len(result.segments)} obb:{len(result.obbs)}"
        cv2.putText(preview, summary, (size[0] + 8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        window = "YOLO26 - Original / Result (Esc to close)"
        try:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, preview.shape[1], preview.shape[0])
            cv2.imshow(window, preview)
            while True:
                if cv2.waitKey(30) & 0xFF in (27, ord("q"), ord("Q")):
                    break
                try:
                    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
        finally:
            try:
                cv2.destroyWindow(window)
            except cv2.error:
                pass
    return image_out, json_out
