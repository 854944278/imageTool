# -*- coding: utf-8 -*-
"""独立可复制的 YOLO26 推理算子库。

融合强类型枚举/结构体接口与原生 ONNX Runtime / 可选 Ultralytics 双后端能力，
支持目标检测（Detect）、实例分割（Segment）和旋转框检测（OBB）。
"""

from .model import (
    YoloModel,
    infer,
    infer_batch,
    load_model,
    prepare_models,
    prepare_onnx_batch_input,
    warmup_model,
)
from .onnx_backend import (
    OnnxRuntimeBackend,
    get_available_onnx_providers,
    prepare_onnx_runtime_dll_search,
)
from .postprocess import (
    bounding_box_from_points,
    corners_to_xywhr,
    merge_same_label_intersections,
    parse_result,
    restore_box,
    restore_boxes,
    restore_obb_corners,
    restore_polygon,
    xywhr_to_corners,
)
from .preprocess import prepare_image
from .types import (
    ImageTransform,
    PreprocessConfig,
    PreprocessMode,
    WarmupResult,
    YoloBox,
    YoloDetection,
    YoloDevice,
    YoloInferenceConfig,
    YoloModelConfig,
    YoloObb,
    YoloPoint,
    YoloResult,
    YoloRuntime,
    YoloSegment,
    YoloStatus,
    YoloTask,
    YoloTiming,
)

__all__ = [
    # 模型生命周期与推理入口
    "YoloModel",
    "load_model",
    "warmup_model",
    "prepare_models",
    "prepare_onnx_batch_input",
    "infer",
    "infer_batch",
    # 原生 ONNX Runtime 后端工具
    "OnnxRuntimeBackend",
    "get_available_onnx_providers",
    "prepare_onnx_runtime_dll_search",
    # 预/后处理公开接口
    "prepare_image",
    "parse_result",
    "merge_same_label_intersections",
    "restore_box",
    "restore_boxes",
    "restore_polygon",
    "restore_obb_corners",
    "xywhr_to_corners",
    "corners_to_xywhr",
    "bounding_box_from_points",
    # 枚举、配置与结果结构
    "YoloTask",
    "YoloDevice",
    "YoloRuntime",
    "YoloStatus",
    "PreprocessMode",
    "YoloModelConfig",
    "PreprocessConfig",
    "YoloInferenceConfig",
    "ImageTransform",
    "YoloPoint",
    "YoloBox",
    "YoloDetection",
    "YoloSegment",
    "YoloObb",
    "YoloTiming",
    "WarmupResult",
    "YoloResult",
]
