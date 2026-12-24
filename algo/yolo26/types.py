# -*- coding: utf-8 -*-
"""YOLO26 强类型枚举、只读配置、坐标变换与结果结构定义。

本模块与具体推理后端（ONNX Runtime / Ultralytics）完全解耦，不依赖任何业务规则或 GUI 框架。
"""

from __future__ import annotations

import math
import numbers
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import List, Optional, Tuple, Union


class YoloTask(Enum):
    """支持的 YOLO26 任务类型。"""

    DETECT = "detect"  # 目标检测：输出轴对齐矩形框、类别与置信度。
    SEGMENT = "segment"  # 实例分割：输出检测框及对应多边形轮廓。
    OBB = "obb"  # 旋转框检测：输出旋转中心、宽高、弧度角、四角点与外接框。


class YoloDevice(Enum):
    """推理设备选择策略。"""

    AUTO = "auto"  # 优先尝试 CUDA，不可用或失败时自动回退到 CPU。
    CPU = "cpu"  # 强制使用 CPU 推理。
    CUDA = "cuda"  # 请求指定 gpu_index 的 CUDA 设备；失败时按 fallback_to_cpu 决定是否回退 CPU。


class YoloRuntime(Enum):
    """模型推理运行时后端。"""

    AUTO = "auto"  # 按模型扩展名自动选择：.onnx 使用 ONNX Runtime，.pt 使用 Ultralytics。
    ONNXRUNTIME = "onnxruntime"  # 直接通过 ONNX Runtime 推理，不依赖 ultralytics/torch。
    ULTRALYTICS = "ultralytics"  # 通过 Ultralytics YOLO 后端推理（支持 .pt 等格式）。


class PreprocessMode(Enum):
    """本库几何预处理模式。"""

    RESIZE_PADDING = "resize_padding"  # 等比例缩放后居中补边至目标画布尺寸。
    PADDING = "padding"  # 不缩放，仅居中补边；输入尺寸大于目标画布时报错。
    NONE = "none"  # 跳过本库缩放与补边，仅做合法性校验、灰度转三通道与可选通道顺序转换。


class YoloStatus(Enum):
    """执行状态（仅代表算法库执行是否成功，不代表产品 OK/NG）。"""

    OK = "Ok"  # 执行成功；零目标也属于 OK。
    ERROR = "ErrorState"  # 加载、预热或推理失败，具体原因见 message。


def _plain(value):
    """递归转换为 JSON 兼容基础类型，仅在序列化边界将枚举转为稳定字符串值。"""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _validate_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer.")
    if int(value) < 1:
        raise ValueError(f"{name} must be positive.")
    return int(value)


def _validate_non_negative_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer.")
    if int(value) < 0:
        raise ValueError(f"{name} must be non-negative.")
    return int(value)


@dataclass(frozen=True)
class YoloModelConfig:
    """模型加载、运行后端、设备选择与预热配置。"""

    task: YoloTask = YoloTask.DETECT
    device: YoloDevice = YoloDevice.AUTO
    gpu_index: int = 0
    runtime: YoloRuntime = YoloRuntime.AUTO
    fallback_to_cpu: bool = True  # CUDA 预热/推理失败时是否自动回退 CPU。
    redirect_stdout_to_stderr: bool = True  # 防止第三方库输出污染长驻 Worker 的 stdout。
    warmup_on_load: bool = False  # True 时 load_model 后立即执行 warmup_model。
    warmup_batch_sizes: Tuple[int, ...] = (1,)  # 预热 batch 列表；动态 ONNX GPU 可设为 (1, 2, 3)。
    warmup_size: int = 640  # 预热空白图默认边长；ONNX 若有固定输入尺寸会优先采用模型静态尺寸。

    def __post_init__(self):
        if not isinstance(self.task, YoloTask):
            raise TypeError("task must be YoloTask.")
        if not isinstance(self.device, YoloDevice):
            raise TypeError("device must be YoloDevice.")
        if not isinstance(self.runtime, YoloRuntime):
            raise TypeError("runtime must be YoloRuntime.")
        object.__setattr__(self, "gpu_index", _validate_non_negative_int(self.gpu_index, "gpu_index"))
        if not isinstance(self.fallback_to_cpu, bool):
            raise TypeError("fallback_to_cpu must be bool.")
        if not isinstance(self.redirect_stdout_to_stderr, bool):
            raise TypeError("redirect_stdout_to_stderr must be bool.")
        if not isinstance(self.warmup_on_load, bool):
            raise TypeError("warmup_on_load must be bool.")
        if not isinstance(self.warmup_batch_sizes, (tuple, list)) or len(self.warmup_batch_sizes) == 0:
            raise TypeError("warmup_batch_sizes must be a non-empty tuple of positive integers.")
        normalized_batches = tuple(
            _validate_positive_int(batch_size, "warmup_batch_sizes item")
            for batch_size in self.warmup_batch_sizes
        )
        object.__setattr__(self, "warmup_batch_sizes", normalized_batches)
        object.__setattr__(self, "warmup_size", _validate_positive_int(self.warmup_size, "warmup_size"))

    def to_dict(self) -> dict:
        """导出 JSON 兼容的配置字典。"""
        return _plain(asdict(self))


@dataclass(frozen=True)
class PreprocessConfig:
    """图像缩放、补边与通道整理配置。"""

    mode: PreprocessMode = PreprocessMode.RESIZE_PADDING
    target_size: Union[int, Tuple[int, int]] = 640  # 整数表示方图，(width, height) 表示矩形画布。
    padding_color: Tuple[int, int, int] = (114, 114, 114)  # 8位 BGR 补边色；先补边再按开关换色。
    convert_bgr_to_rgb: bool = False  # 控制 prepare_image 独立调用时的输出通道顺序。

    def __post_init__(self):
        if not isinstance(self.mode, PreprocessMode):
            raise TypeError("mode must be PreprocessMode.")
        if isinstance(self.target_size, (tuple, list)):
            if len(self.target_size) != 2:
                raise ValueError("target_size tuple must contain exactly (width, height).")
            width = _validate_positive_int(self.target_size[0], "target_size width")
            height = _validate_positive_int(self.target_size[1], "target_size height")
            object.__setattr__(self, "target_size", (width, height))
        else:
            size = _validate_positive_int(self.target_size, "target_size")
            object.__setattr__(self, "target_size", size)

        if not isinstance(self.padding_color, tuple) or len(self.padding_color) != 3:
            raise TypeError("padding_color must be a three-element tuple.")
        normalized_color = []
        for value in self.padding_color:
            if isinstance(value, bool) or not isinstance(value, numbers.Integral):
                raise ValueError("padding_color values must be integers in [0, 255].")
            if not 0 <= int(value) <= 255:
                raise ValueError("padding_color values must be integers in [0, 255].")
            normalized_color.append(int(value))
        object.__setattr__(self, "padding_color", tuple(normalized_color))
        if not isinstance(self.convert_bgr_to_rgb, bool):
            raise TypeError("convert_bgr_to_rgb must be bool.")

    @property
    def target_width(self) -> int:
        """目标画布宽度（px）。"""
        return self.target_size[0] if isinstance(self.target_size, tuple) else self.target_size

    @property
    def target_height(self) -> int:
        """目标画布高度（px）。"""
        return self.target_size[1] if isinstance(self.target_size, tuple) else self.target_size

    def to_dict(self) -> dict:
        """导出 JSON 兼容的配置字典。"""
        return _plain(asdict(self))


@dataclass(frozen=True)
class YoloInferenceConfig:
    """单图与批量推理共用配置，与模型加载解耦，可每次调用独立调整。"""

    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    confidence_threshold: float = 0.25  # 置信度阈值，范围 [0, 1]。
    iou_threshold: float = 0.45  # IoU 阈值，范围 [0, 1]（供非端到端模型或 Ultralytics 后端使用）。
    merge_same_label: bool = False  # 可选同类相交检测框合并（交集框规则，不影响分割轮廓与 OBB）。
    include_segments: bool = True  # 分割任务下是否解析多边形轮廓。
    clip_boxes: bool = True  # 还原检测框与分割轮廓时是否裁剪至输入图边界。
    clip_obb_corners: bool = False  # 还原 OBB 角点时是否裁剪边界（默认 False 以保持旋转边角度准确）。

    def __post_init__(self):
        if not isinstance(self.preprocess, PreprocessConfig):
            raise TypeError("preprocess must be PreprocessConfig.")
        for name in ("confidence_threshold", "iou_threshold"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise TypeError(f"{name} must be a number.")
            numeric = float(value)
            if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
                raise ValueError(f"{name} must be in [0, 1].")
            object.__setattr__(self, name, numeric)
        for name in ("merge_same_label", "include_segments", "clip_boxes", "clip_obb_corners"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool.")

    def to_dict(self) -> dict:
        """导出包含嵌套预处理参数的配置字典。"""
        return _plain(asdict(self))


@dataclass(frozen=True)
class ImageTransform:
    """输入图到预处理画布的几何变换记录，用于后处理精确逆变换。"""

    original_width: int
    original_height: int
    resized_width: int
    resized_height: int
    pad_left: int = 0
    pad_top: int = 0
    pad_right: int = 0
    pad_bottom: int = 0

    def __post_init__(self):
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, numbers.Integral):
                raise TypeError(f"{name} must be an integer.")
            min_value = 0 if name.startswith("pad_") else 1
            if int(value) < min_value:
                raise ValueError(f"invalid transform dimension: {name}")
            object.__setattr__(self, name, int(value))

    @property
    def scale_x(self) -> float:
        """按实际取整后的横向缩放比例。"""
        return self.resized_width / self.original_width

    @property
    def scale_y(self) -> float:
        """按实际取整后的纵向缩放比例。"""
        return self.resized_height / self.original_height

    @property
    def canvas_width(self) -> int:
        """预处理输出画布宽度（px）。"""
        return self.resized_width + self.pad_left + self.pad_right

    @property
    def canvas_height(self) -> int:
        """预处理输出画布高度（px）。"""
        return self.resized_height + self.pad_top + self.pad_bottom


@dataclass(frozen=True)
class YoloPoint:
    """输入图坐标系下的二维点（单位：px，左上角为原点）。"""

    x: float
    y: float


@dataclass(frozen=True)
class YoloBox:
    """轴对齐矩形框，统一采用 xywh 表示（单位：px）。"""

    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class YoloDetection:
    """目标检测框结果项。"""

    label: str
    class_id: int
    confidence: float
    box: YoloBox  # 还原至本次输入图坐标系的检测框。
    preprocessed_box: Optional[YoloBox] = None  # 预处理画布坐标系下的原始框，便于排查变换。
    merged_count: int = 1  # 同类交集合并计数，未合并时为 1。


@dataclass
class YoloSegment:
    """实例分割结果项，与原始检测实例一一对应，不参与框合并。"""

    label: str
    class_id: int
    confidence: float
    box: YoloBox
    polygon: List[YoloPoint] = field(default_factory=list)
    preprocessed_box: Optional[YoloBox] = None
    preprocessed_polygon: List[YoloPoint] = field(default_factory=list)


@dataclass(frozen=True)
class YoloObb:
    """旋转框（OBB）检测结果项。"""

    label: str
    class_id: int
    confidence: float
    cx: float  # 输入图坐标系下的旋转框中心 X（px）。
    cy: float  # 输入图坐标系下的旋转框中心 Y（px）。
    width: float  # 输入图坐标系下的旋转框宽（px）。
    height: float  # 输入图坐标系下的旋转框高（px）。
    angle_rad: float  # 旋转角度（弧度，与 Ultralytics OBB 约定一致）。
    corners: Tuple[YoloPoint, YoloPoint, YoloPoint, YoloPoint]  # 输入图坐标系下顺次 4 角点。
    box: YoloBox  # 由 4 角点计算得到的外接轴对齐矩形框。
    preprocessed_corners: Optional[Tuple[YoloPoint, YoloPoint, YoloPoint, YoloPoint]] = None

    @property
    def angle_deg(self) -> float:
        """旋转角度（角度制）。"""
        return math.degrees(self.angle_rad)


@dataclass
class YoloTiming:
    """分阶段耗时（毫秒）；批量推理时 preprocess_ms 与 inference_ms 为整批共享值，不可逐图累加。"""

    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0
    batch_size: int = 1


@dataclass
class WarmupResult:
    """单模型预热及设备选定结果。"""

    status: YoloStatus
    model_path: str
    runtime: YoloRuntime
    requested_device: YoloDevice
    device: str = ""  # 实际生效设备，例如 "cuda:0" 或 "cpu"。
    device_name: str = ""
    elapsed_ms: float = 0.0
    fallback: bool = False
    fallback_reason: str = ""
    batch_inference_available: bool = False
    warmed_batch_sizes: List[int] = field(default_factory=list)
    batch_message: str = ""
    message: str = ""

    def to_dict(self) -> dict:
        """转换为 JSON 兼容字典。"""
        return _plain(asdict(self))


@dataclass
class YoloResult:
    """单张图像的推理结果结构，所有坐标均相对于本次传入的输入图像。"""

    status: YoloStatus
    message: str
    model_path: str
    config: YoloInferenceConfig
    task: YoloTask = YoloTask.DETECT
    detections: List[YoloDetection] = field(default_factory=list)
    segments: List[YoloSegment] = field(default_factory=list)
    obbs: List[YoloObb] = field(default_factory=list)
    raw_detections: List[YoloDetection] = field(default_factory=list)
    transform: Optional[ImageTransform] = None
    timing: YoloTiming = field(default_factory=YoloTiming)

    def to_dict(self) -> dict:
        """递归转换为独立 JSON 兼容字典。"""
        return _plain(asdict(self))
