# -*- coding: utf-8 -*-
"""YOLO26 模型加载、显式预热/设备回退、单图与批量推理统一入口（仅接收内存图像）。"""

from __future__ import annotations

import contextlib
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .onnx_backend import OnnxRuntimeBackend, get_available_onnx_providers
from .postprocess import merge_same_label_intersections, parse_result
from .preprocess import prepare_image
from .types import (
    ImageTransform,
    PreprocessConfig,
    WarmupResult,
    YoloDevice,
    YoloInferenceConfig,
    YoloModelConfig,
    YoloResult,
    YoloRuntime,
    YoloStatus,
    YoloTiming,
)


@dataclass
class YoloModel:
    """模型上下文与运行状态，供单图/批量推理重复复用。"""

    model_path: str
    config: YoloModelConfig
    runtime: YoloRuntime = YoloRuntime.AUTO
    model_format: str = ""
    model: object = None
    status: YoloStatus = YoloStatus.ERROR
    message: str = ""
    onnx_providers: List[str] = field(default_factory=list)
    active_device: str = ""  # 预热或首次推理后锁定的实际设备（如 "cuda:0" / "cpu"）。
    device_name: str = ""
    warmed_up: bool = False
    warmup_result: Optional[WarmupResult] = None


def _redirect_ultralytics_logger_to_stderr() -> None:
    """将 Ultralytics LOGGER 绑定流切换到 stderr，防止污染 stdout 协议。"""
    try:
        from ultralytics.utils import LOGGER

        for handler in LOGGER.handlers:
            if hasattr(handler, "setStream"):
                handler.setStream(sys.stderr)
            elif hasattr(handler, "stream"):
                handler.stream = sys.stderr
    except Exception:
        pass


def _get_torch_cuda_info(gpu_index: int = 0) -> dict:
    """安全探测 PyTorch CUDA 状态，未安装 torch 时优雅返回不可用而不报错。"""
    try:
        import torch

        if not torch.cuda.is_available():
            return {"cuda_available": False, "device_name": "CPU", "message": "PyTorch CUDA unavailable."}
        device_count = torch.cuda.device_count()
        if gpu_index >= device_count:
            return {
                "cuda_available": False,
                "device_name": "CPU",
                "message": f"Requested gpu_index={gpu_index} out of range (available={device_count}).",
            }
        return {
            "cuda_available": True,
            "device_name": str(torch.cuda.get_device_name(gpu_index)),
            "message": "PyTorch CUDA available.",
        }
    except Exception as exc:
        return {"cuda_available": False, "device_name": "CPU", "message": f"PyTorch CUDA probe failed: {exc}"}


def _try_torch_cuda_synchronize(device: str) -> None:
    if not str(device).startswith("cuda"):
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _try_torch_cuda_empty_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _resolve_runtime(path: Path, requested_runtime: YoloRuntime) -> Tuple[Optional[YoloRuntime], str]:
    suffix = path.suffix.lower()
    if requested_runtime is YoloRuntime.AUTO:
        if suffix == ".onnx":
            return YoloRuntime.ONNXRUNTIME, ""
        if suffix == ".pt":
            return YoloRuntime.ULTRALYTICS, ""
        return (
            None,
            f"Unsupported model suffix '{suffix or '(none)'}' for AUTO runtime; "
            "use .onnx/.pt or explicitly specify runtime=YoloRuntime.ULTRALYTICS.",
        )
    if requested_runtime is YoloRuntime.ONNXRUNTIME and suffix != ".onnx":
        return None, f"YoloRuntime.ONNXRUNTIME requires a .onnx file, got '{suffix or '(none)'}'."
    return requested_runtime, ""


def load_model(model_path, config: Optional[YoloModelConfig] = None) -> YoloModel:
    """加载本地 ``.onnx`` 或 ``.pt`` 模型并返回可复用的 ``YoloModel`` 上下文。

    - ``.onnx`` 默认直接走原生 ONNX Runtime，无需安装 ``ultralytics`` 或 ``torch``。
    - ``.pt`` 按需延迟导入 ``ultralytics``。
    - 参数类型错误抛出 ``TypeError``；文件缺失、依赖缺失或加载失败返回 ``status=YoloStatus.ERROR``。
    - 当 ``config.warmup_on_load=True`` 时，加载完成后立即执行 ``warmup_model``。
    """
    if config is None:
        config = YoloModelConfig()
    if not isinstance(config, YoloModelConfig):
        raise TypeError("config must be YoloModelConfig.")
    if not isinstance(model_path, (str, os.PathLike)):
        raise TypeError("model_path must be a local path string or PathLike.")

    path = Path(model_path).expanduser()
    model_format = path.suffix.lower().lstrip(".")
    context = YoloModel(
        model_path=str(path),
        config=config,
        runtime=config.runtime,
        model_format=model_format,
    )
    if not path.is_file():
        context.message = f"Model file does not exist: {path}"
        return context

    resolved_runtime, runtime_err = _resolve_runtime(path, config.runtime)
    if resolved_runtime is None:
        context.message = runtime_err
        return context
    context.runtime = resolved_runtime

    try:
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        if resolved_runtime is YoloRuntime.ONNXRUNTIME:
            providers = get_available_onnx_providers()
            context.onnx_providers = providers
            context.model = OnnxRuntimeBackend(str(path), config.task, providers)
            context.status = YoloStatus.OK
            context.message = "YOLO26 ONNX Runtime model loaded."
        else:
            if config.redirect_stdout_to_stderr:
                _redirect_ultralytics_logger_to_stderr()
            from ultralytics import YOLO

            stdout_ctx = (
                contextlib.redirect_stdout(sys.stderr)
                if config.redirect_stdout_to_stderr
                else contextlib.nullcontext()
            )
            with stdout_ctx:
                backend_model = YOLO(str(path), task=config.task.value)
            actual_task = getattr(backend_model, "task", None)
            if isinstance(actual_task, str) and actual_task.strip() and actual_task.strip().lower() != config.task.value:
                raise ValueError(
                    f"Model task '{actual_task}' does not match configured task '{config.task.value}'."
                )
            context.model = backend_model
            context.status = YoloStatus.OK
            context.message = "YOLO26 Ultralytics model loaded."
    except Exception as exc:
        context.model = None
        context.status = YoloStatus.ERROR
        context.message = f"YOLO26 model load failed: {exc}"
        return context

    if config.warmup_on_load:
        warmup = warmup_model(context)
        if warmup.status is not YoloStatus.OK:
            context.status = YoloStatus.ERROR
            context.message = warmup.message or "YOLO26 model warmup failed."
    return context


def _resolve_candidate_device(context: YoloModel) -> Tuple[str, str, str]:
    """根据模型配置与当前环境计算首选推理设备，返回 ``(device_str, gpu_name, info_reason)``。"""
    device_policy = context.config.device
    gpu_index = context.config.gpu_index

    if device_policy is YoloDevice.CPU:
        return "cpu", "CPU", ""

    torch_info = _get_torch_cuda_info(gpu_index)
    detected_gpu_name = torch_info["device_name"] if torch_info["cuda_available"] else ""

    if device_policy is YoloDevice.CUDA:
        return f"cuda:{gpu_index}", detected_gpu_name or f"CUDA:{gpu_index}", ""

    # YoloDevice.AUTO
    if context.runtime is YoloRuntime.ONNXRUNTIME:
        if "CUDAExecutionProvider" in context.onnx_providers:
            return f"cuda:{gpu_index}", detected_gpu_name or "ONNX CUDAExecutionProvider", ""
        return "cpu", "CPU", "ONNX Runtime CUDAExecutionProvider unavailable; using CPU."

    if torch_info["cuda_available"]:
        return f"cuda:{gpu_index}", detected_gpu_name, ""
    return "cpu", "CPU", str(torch_info.get("message", "CUDA unavailable; using CPU."))


def _validate_cuda_prerequisites(context: YoloModel, device: str) -> None:
    if not str(device).startswith("cuda"):
        return
    if context.runtime is YoloRuntime.ONNXRUNTIME:
        if "CUDAExecutionProvider" not in context.onnx_providers:
            raise RuntimeError(
                "ONNX Runtime requested CUDA but CUDAExecutionProvider is not installed."
            )
    elif context.runtime is YoloRuntime.ULTRALYTICS:
        # 仅在真实 Ultralytics 后端（非测试替身）且安装了 torch 时检查 CUDA
        torch_info = _get_torch_cuda_info(context.config.gpu_index)
        if not torch_info["cuda_available"]:
            raise RuntimeError(
                f"Ultralytics requested CUDA but PyTorch CUDA is unavailable: {torch_info['message']}"
            )


def _call_backend_predict(
    context: YoloModel,
    sources: Sequence[np.ndarray],
    device: str,
    confidence_threshold: float,
    iou_threshold: float,
    target_size: Tuple[int, int],
    preprocessed_batch: Optional[np.ndarray] = None,
):
    """统一调用 ONNX Runtime 或 Ultralytics 后端的 ``predict`` 方法。"""
    kwargs = {
        "source": list(sources),
        "conf": float(confidence_threshold),
        "iou": float(iou_threshold),
        "device": device,
        "verbose": False,
    }
    if context.runtime is YoloRuntime.ONNXRUNTIME:
        if preprocessed_batch is not None:
            kwargs["preprocessed_batch"] = preprocessed_batch
    else:
        # Ultralytics imgsz 接收 int 或 (height, width)
        target_w, target_h = target_size
        kwargs["imgsz"] = target_w if target_w == target_h else (target_h, target_w)

    stdout_ctx = (
        contextlib.redirect_stdout(sys.stderr)
        if context.config.redirect_stdout_to_stderr
        else contextlib.nullcontext()
    )
    with stdout_ctx:
        return context.model.predict(**kwargs)


def warmup_model(
    context: YoloModel,
    batch_sizes: Optional[Sequence[int]] = None,
    warmup_size: Optional[int] = None,
) -> WarmupResult:
    """对已加载模型执行显式预热并锁定运行设备；支持 CUDA 失败自动回退 CPU 与多 batch 预热。"""
    if not isinstance(context, YoloModel):
        raise TypeError("context must be YoloModel.")

    if context.status is not YoloStatus.OK or context.model is None:
        result = WarmupResult(
            status=YoloStatus.ERROR,
            model_path=context.model_path,
            runtime=context.runtime,
            requested_device=context.config.device,
            message=context.message or "Model is not loaded.",
        )
        context.warmup_result = result
        return result

    raw_batches = context.config.warmup_batch_sizes if batch_sizes is None else tuple(batch_sizes)
    normalized_batches: List[int] = []
    for item in raw_batches:
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            raise ValueError("batch_sizes must contain positive integers.")
        if item not in normalized_batches:
            normalized_batches.append(item)
    if 1 not in normalized_batches:
        normalized_batches.insert(0, 1)
    else:
        normalized_batches.remove(1)
        normalized_batches.insert(0, 1)

    if warmup_size is not None:
        if isinstance(warmup_size, bool) or not isinstance(warmup_size, int) or warmup_size < 1:
            raise ValueError("warmup_size must be a positive integer.")
        img_h = img_w = warmup_size
    elif (
        isinstance(context.model, OnnxRuntimeBackend)
        and context.model.static_input_height is not None
        and context.model.static_input_width is not None
    ):
        img_h = context.model.static_input_height
        img_w = context.model.static_input_width
    else:
        img_h = img_w = context.config.warmup_size

    dummy_image = np.zeros((img_h, img_w, 3), dtype=np.uint8)
    candidate_device, detected_gpu_name, info_reason = _resolve_candidate_device(context)
    final_device = candidate_device
    fallback = False
    fallback_reason = ""

    start_time = time.perf_counter()

    def _run_one(dev: str, count: int) -> None:
        if context.runtime is YoloRuntime.ONNXRUNTIME or context.runtime is YoloRuntime.ULTRALYTICS:
            _validate_cuda_prerequisites(context, dev)
        _try_torch_cuda_synchronize(dev)
        _call_backend_predict(
            context=context,
            sources=[dummy_image for _ in range(count)],
            device=dev,
            confidence_threshold=0.25,
            iou_threshold=0.45,
            target_size=(img_w, img_h),
        )
        _try_torch_cuda_synchronize(dev)

    try:
        _run_one(candidate_device, 1)
    except Exception as exc:
        allow_fallback = context.config.fallback_to_cpu or context.config.device is YoloDevice.AUTO
        if candidate_device.startswith("cuda") and allow_fallback:
            fallback = True
            fallback_reason = f"CUDA warmup failed on {candidate_device}, fell back to CPU: {exc}"
            final_device = "cpu"
            _try_torch_cuda_empty_cache()
            try:
                _run_one("cpu", 1)
            except Exception as cpu_exc:
                elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
                err_msg = f"CUDA and CPU warmup both failed: cuda={exc}; cpu={cpu_exc}"
                result = WarmupResult(
                    status=YoloStatus.ERROR,
                    model_path=context.model_path,
                    runtime=context.runtime,
                    requested_device=context.config.device,
                    device="",
                    device_name="",
                    elapsed_ms=elapsed_ms,
                    fallback=True,
                    fallback_reason=err_msg,
                    message=err_msg,
                )
                context.active_device = ""
                context.device_name = ""
                context.warmed_up = False
                context.warmup_result = result
                return result
        else:
            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
            err_msg = f"Model warmup failed on {candidate_device}: {exc}"
            result = WarmupResult(
                status=YoloStatus.ERROR,
                model_path=context.model_path,
                runtime=context.runtime,
                requested_device=context.config.device,
                device="",
                device_name="",
                elapsed_ms=elapsed_ms,
                fallback=False,
                fallback_reason="",
                message=err_msg,
            )
            context.active_device = ""
            context.device_name = ""
            context.warmed_up = False
            context.warmup_result = result
            return result

    if info_reason and not fallback_reason and context.config.device is YoloDevice.AUTO and final_device == "cpu":
        fallback = True
        fallback_reason = info_reason

    warmed_batches = [1]
    batch_available = False
    batch_message = ""
    extra_batches = [b for b in normalized_batches if b > 1]
    if extra_batches:
        try:
            for batch_count in extra_batches:
                _run_one(final_device, batch_count)
                warmed_batches.append(batch_count)
            batch_available = True
            batch_message = f"Batch warmup succeeded for sizes {warmed_batches}."
        except Exception as batch_exc:
            batch_available = len(warmed_batches) > 1
            batch_message = (
                f"Batch warmup stopped at size {batch_count}; single-image inference remains available: {batch_exc}"
            )
    else:
        static_batch = getattr(context.model, "static_batch_size", None)
        batch_available = static_batch is None or static_batch > 1

    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
    device_name = detected_gpu_name if final_device.startswith("cuda") else "CPU"
    result = WarmupResult(
        status=YoloStatus.OK,
        model_path=context.model_path,
        runtime=context.runtime,
        requested_device=context.config.device,
        device=final_device,
        device_name=device_name,
        elapsed_ms=elapsed_ms,
        fallback=fallback,
        fallback_reason=fallback_reason,
        batch_inference_available=batch_available,
        warmed_batch_sizes=warmed_batches,
        batch_message=batch_message,
        message="Model warmup finished.",
    )
    context.active_device = final_device
    context.device_name = device_name
    context.warmed_up = True
    context.warmup_result = result
    return result


def prepare_models(
    models: Sequence[Optional[YoloModel]],
    batch_sizes: Optional[Sequence[int]] = None,
    warmup_size: Optional[int] = None,
) -> List[WarmupResult]:
    """独立预热多个模型上下文；单个模型 GPU 回退不影响其他模型的设备策略。"""
    results: List[WarmupResult] = []
    for model in models:
        if model is None:
            continue
        results.append(warmup_model(model, batch_sizes=batch_sizes, warmup_size=warmup_size))
    return results


def prepare_onnx_batch_input(
    context: YoloModel,
    images: Sequence[np.ndarray],
    preprocess_config: Optional[PreprocessConfig] = None,
) -> Tuple[Optional[np.ndarray], List[ImageTransform], float]:
    """为共享同一组输入图的多 ONNX 模型场景预先构造一次 NCHW float32 批量张量。

    返回 ``(batch_tensor, transforms, elapsed_ms)``；非 ONNX Runtime 模型时返回 ``(None, transforms, elapsed_ms)``。
    """
    if not isinstance(context, YoloModel):
        raise TypeError("context must be YoloModel.")
    if not isinstance(images, (list, tuple)):
        raise TypeError("images must be a list or tuple of numpy images.")
    if not images:
        return None, [], 0.0

    prep_cfg = PreprocessConfig() if preprocess_config is None else preprocess_config
    start_time = time.perf_counter()
    prepared = [prepare_image(image, prep_cfg) for image in images]
    transforms = [transform for _, transform in prepared]
    if not isinstance(context.model, OnnxRuntimeBackend):
        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        return None, transforms, elapsed_ms

    bgr_sources = [
        cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if prep_cfg.convert_bgr_to_rgb else img
        for img, _ in prepared
    ]
    batch_tensor, _ = context.model.prepare_batch_input(bgr_sources)
    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
    return batch_tensor, transforms, elapsed_ms


def _extract_backend_timing(raw_result, fallback_inference_ms: float) -> Tuple[float, float, float]:
    """统一读取 ONNX Runtime 或 Ultralytics 单项结果的预/推/后处理耗时（ms）。"""
    runtime_timing = getattr(raw_result, "runtime_timing", None)
    if isinstance(runtime_timing, dict) and runtime_timing:
        return (
            float(runtime_timing.get("preprocess_ms", 0.0)),
            float(runtime_timing.get("inference_ms", 0.0)),
            float(runtime_timing.get("postprocess_ms", 0.0)),
        )
    speed = getattr(raw_result, "speed", None)
    if isinstance(speed, dict) and speed:
        return (
            float(speed.get("preprocess", 0.0)),
            float(speed.get("inference", 0.0)),
            float(speed.get("postprocess", 0.0)),
        )
    return 0.0, float(fallback_inference_ms), 0.0


def infer(
    context: YoloModel,
    image: np.ndarray,
    config: Optional[YoloInferenceConfig] = None,
) -> YoloResult:
    """对单张 ``uint8`` 灰度或 BGR 内存图执行推理，返回 ``YoloResult``。"""
    return infer_batch(context, [image], config)[0]


def infer_batch(
    context: YoloModel,
    images: Sequence[np.ndarray],
    config: Optional[YoloInferenceConfig] = None,
    preprocessed_batch: Optional[np.ndarray] = None,
) -> List[YoloResult]:
    """一次后端调用处理图像列表/元组，按输入顺序返回等长的 ``YoloResult`` 列表。

    - 仅接收内存 ``uint8`` 灰度或 BGR NumPy 数组；空列表返回 ``[]``。
    - 非法参数或非法图像输入抛出 ``TypeError`` / ``ValueError``。
    - 模型未就绪、后端执行失败或结果解析失败时，整批返回 ``YoloStatus.ERROR`` 与原因。
    - 若未显式调用 ``warmup_model``，首次推理自动选定设备并在允许回退时于 CUDA 失败后回退 CPU。
    """
    if not isinstance(context, YoloModel):
        raise TypeError("context must be YoloModel.")
    if config is None:
        config = YoloInferenceConfig()
    if not isinstance(config, YoloInferenceConfig):
        raise TypeError("config must be YoloInferenceConfig.")
    if not isinstance(images, (list, tuple)):
        raise TypeError("images must be a list or tuple of numpy images.")
    if not images:
        return []

    prep_start = time.perf_counter()
    prepared = [prepare_image(image, config.preprocess) for image in images]
    lib_preprocess_ms = (time.perf_counter() - prep_start) * 1000.0

    if context.status is not YoloStatus.OK or context.model is None:
        return [
            YoloResult(
                status=YoloStatus.ERROR,
                message=context.message or "Model unavailable.",
                model_path=context.model_path,
                config=config,
                task=context.config.task,
                transform=transform,
            )
            for _, transform in prepared
        ]

    # ONNX Runtime 后端与 Ultralytics NumPy 入口均按 BGR 解释输入并自行转 RGB，避免重复换色。
    sources = [
        cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if config.preprocess.convert_bgr_to_rgb else image
        for image, _ in prepared
    ]
    target_wh = (config.preprocess.target_width, config.preprocess.target_height)

    if context.active_device:
        selected_device = context.active_device
        detected_gpu_name = context.device_name
    else:
        selected_device, detected_gpu_name, _ = _resolve_candidate_device(context)

    def _run_predict(dev: str):
        if isinstance(context.model, OnnxRuntimeBackend):
            _validate_cuda_prerequisites(context, dev)
        return _call_backend_predict(
            context=context,
            sources=sources,
            device=dev,
            confidence_threshold=config.confidence_threshold,
            iou_threshold=config.iou_threshold,
            target_size=target_wh,
            preprocessed_batch=preprocessed_batch,
        )

    try:
        infer_start = time.perf_counter()
        try:
            backend_results = _run_predict(selected_device)
        except Exception as first_exc:
            allow_fallback = (
                not context.active_device
                and selected_device.startswith("cuda")
                and (context.config.fallback_to_cpu or context.config.device is YoloDevice.AUTO)
            )
            if not allow_fallback:
                raise first_exc
            _try_torch_cuda_empty_cache()
            selected_device = "cpu"
            detected_gpu_name = "CPU"
            infer_start = time.perf_counter()
            backend_results = _run_predict("cpu")

        wall_inference_ms = (time.perf_counter() - infer_start) * 1000.0
        if not context.active_device:
            context.active_device = selected_device
            context.device_name = detected_gpu_name if selected_device.startswith("cuda") else "CPU"

        if len(backend_results) != len(images):
            raise RuntimeError(
                f"Batch result count mismatch: expected={len(images)}, actual={len(backend_results)}."
            )

        responses: List[YoloResult] = []
        for raw, (_, transform) in zip(backend_results, prepared):
            post_start = time.perf_counter()
            detections, segments, obbs = parse_result(
                raw,
                transform=transform,
                task=context.config.task,
                include_segments=config.include_segments,
                clip_boxes=config.clip_boxes,
                clip_obb_corners=config.clip_obb_corners,
            )
            merged = (
                merge_same_label_intersections(detections)
                if (config.merge_same_label and detections)
                else detections
            )
            lib_postprocess_ms = (time.perf_counter() - post_start) * 1000.0
            be_pre_ms, be_inf_ms, be_post_ms = _extract_backend_timing(raw, wall_inference_ms)
            responses.append(
                YoloResult(
                    status=YoloStatus.OK,
                    message="YOLO26 inference finished.",
                    model_path=context.model_path,
                    config=config,
                    task=context.config.task,
                    detections=merged,
                    segments=segments,
                    obbs=obbs,
                    raw_detections=detections if (config.merge_same_label and detections) else [],
                    transform=transform,
                    timing=YoloTiming(
                        preprocess_ms=round(lib_preprocess_ms + be_pre_ms, 3),
                        inference_ms=round(be_inf_ms, 3),
                        postprocess_ms=round(be_post_ms + lib_postprocess_ms, 3),
                        batch_size=len(images),
                    ),
                )
            )
        return responses
    except Exception as exc:
        return [
            YoloResult(
                status=YoloStatus.ERROR,
                message=f"YOLO26 inference failed: {exc}",
                model_path=context.model_path,
                config=config,
                task=context.config.task,
                transform=transform,
            )
            for _, transform in prepared
        ]
