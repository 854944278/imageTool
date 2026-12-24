# -*- coding: utf-8 -*-
"""YOLO26 旋转框（OBB）检测例程：修改顶部路径后可直接运行。"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from algo.yolo26 import (
    PreprocessConfig,
    PreprocessMode,
    YoloDevice,
    YoloInferenceConfig,
    YoloModelConfig,
    YoloStatus,
    YoloTask,
    infer,
    load_model,
    warmup_model,
)
from algo.yolo26.examples.common_output import save_and_show


# ==================== 修改这里后直接运行 ====================
MODEL_PATH = r"D:\models\chip-obb.onnx"  # 支持 .onnx（原生 ORT）或 .pt（Ultralytics）
IMAGE_PATH = r"D:\images\part.png"
OUTPUT_DIR = None
SHOW_WINDOW = True

MODEL_CONFIG = YoloModelConfig(
    task=YoloTask.OBB,
    device=YoloDevice.AUTO,
    gpu_index=0,
    fallback_to_cpu=True,
)
INFERENCE_CONFIG = YoloInferenceConfig(
    preprocess=PreprocessConfig(mode=PreprocessMode.RESIZE_PADDING, target_size=640),
    confidence_threshold=0.25,
    iou_threshold=0.45,
    clip_obb_corners=False,
)
# ===========================================================


def main():
    image_path = Path(IMAGE_PATH).expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"请修改顶部 IMAGE_PATH，图片不存在：{image_path}")
    encoded = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED) if encoded.size else None
    if image is None:
        raise ValueError("无法解码输入图片。")

    model = load_model(MODEL_PATH, MODEL_CONFIG)
    if model.status is not YoloStatus.OK:
        raise RuntimeError(model.message)
    warmup = warmup_model(model)
    if warmup.status is not YoloStatus.OK:
        raise RuntimeError(warmup.message)

    result = infer(model, image, INFERENCE_CONFIG)
    if result.status is not YoloStatus.OK:
        raise RuntimeError(result.message)

    output_dir = Path(OUTPUT_DIR) if OUTPUT_DIR is not None else image_path.parent / "yolo26_obb_results"
    return save_and_show(image, result, image_path, output_dir, SHOW_WINDOW)


if __name__ == "__main__":
    main()
