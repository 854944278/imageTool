# -*- coding: utf-8 -*-
"""原生 ONNX Runtime 推理后端：支持 YOLO26 Detect / Segment / OBB，无 Ultralytics/PyTorch 依赖。"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .postprocess import xywhr_to_corners
from .types import YoloTask

# Windows 进程生命周期内保持 DLL 目录句柄引用，避免被 GC 释放。
_ONNX_DLL_DIRECTORY_HANDLES: list = []
_ONNX_DLL_SEARCH_READY = False


def prepare_onnx_runtime_dll_search() -> None:
    """在 Windows 下优先从当前 Python/Conda 环境加载 CUDA/cuDNN 运行库，避免被系统旧版本抢占。"""
    global _ONNX_DLL_SEARCH_READY
    if _ONNX_DLL_SEARCH_READY:
        return
    _ONNX_DLL_SEARCH_READY = True
    if os.name != "nt":
        return

    environment_root = os.path.abspath(sys.prefix)
    library_root = os.path.join(environment_root, "Library")
    library_bin = os.path.join(library_root, "bin")
    if not os.path.isdir(library_bin):
        return

    if hasattr(os, "add_dll_directory"):
        for directory in (library_bin, os.path.join(environment_root, "DLLs"), environment_root):
            if os.path.isdir(directory):
                try:
                    _ONNX_DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(directory))
                except OSError:
                    pass

    path_entries = [library_bin, os.path.join(environment_root, "Scripts"), environment_root]
    current_path = os.environ.get("PATH", "")
    os.environ["PATH"] = os.pathsep.join(path_entries + [current_path])

    try:
        cuda_runtime_exists = any(
            file_name.lower().startswith(("cudart", "cublas", "cudnn"))
            for file_name in os.listdir(library_bin)
        )
        if cuda_runtime_exists:
            os.environ["CUDA_PATH"] = library_root
    except OSError:
        pass


def get_available_onnx_providers() -> List[str]:
    """查询当前环境可用的 ONNX Runtime 执行 Provider 列表。"""
    prepare_onnx_runtime_dll_search()
    import onnxruntime as ort

    return list(ort.get_available_providers())


class _OnnxBoxItem:
    """与 Ultralytics 单个 Box 兼容的轻量适配对象。"""

    def __init__(self, xyxy: Sequence[float], confidence: float, class_id: int):
        self.xyxy = np.asarray([xyxy], dtype=np.float32)
        self.conf = np.asarray([confidence], dtype=np.float32)
        self.cls = np.asarray([class_id], dtype=np.float32)


class _OnnxMasks:
    """与 Ultralytics ``result.masks`` 兼容的轻量轮廓容器。"""

    def __init__(self, polygons: List[np.ndarray]):
        self.xy = polygons


class _OnnxObb:
    """与 Ultralytics ``result.obb`` 兼容的旋转框容器。"""

    def __init__(self, xywhr_rows, corners_rows, conf_rows, cls_rows):
        if xywhr_rows:
            self.xywhr = np.asarray(xywhr_rows, dtype=np.float32)
            self.xyxyxyxy = np.asarray(corners_rows, dtype=np.float32)
            self.conf = np.asarray(conf_rows, dtype=np.float32)
            self.cls = np.asarray(cls_rows, dtype=np.float32)
        else:
            self.xywhr = np.empty((0, 5), dtype=np.float32)
            self.xyxyxyxy = np.empty((0, 4, 2), dtype=np.float32)
            self.conf = np.empty((0,), dtype=np.float32)
            self.cls = np.empty((0,), dtype=np.float32)

    def __len__(self) -> int:
        return int(self.xywhr.shape[0])


class _OnnxResult:
    """将单张 ONNX Runtime 推理输出封装为与 Ultralytics ``Result`` 统一的后处理接口。"""

    def __init__(
        self,
        names: Dict[int, str],
        boxes: List[_OnnxBoxItem],
        polygons: Optional[List[np.ndarray]] = None,
        obb: Optional[_OnnxObb] = None,
        runtime_timing: Optional[Dict[str, float]] = None,
    ):
        self.names = names
        self.boxes = boxes
        self.masks = _OnnxMasks(polygons or []) if polygons is not None else None
        self.obb = obb
        self.runtime_timing = dict(runtime_timing or {})


def _parse_metadata_names(metadata) -> Dict[int, str]:
    """解析 ONNX 模型自定义元数据中的类别名称字典/列表。"""
    if not isinstance(metadata, dict):
        return {}
    raw_names = metadata.get("names", "")
    if not raw_names:
        return {}
    for parser in (ast.literal_eval, json.loads):
        try:
            parsed = parser(raw_names)
            if isinstance(parsed, dict):
                return {int(key): str(value) for key, value in parsed.items()}
            if isinstance(parsed, (list, tuple)):
                return {index: str(value) for index, value in enumerate(parsed)}
        except Exception:
            continue
    return {}


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(value, -50.0, 50.0)))


class OnnxRuntimeBackend:
    """直接使用 ONNX Runtime 执行 YOLO26 Detect / Segment / OBB 推理。"""

    def __init__(
        self,
        model_path: str,
        task: YoloTask,
        onnx_providers: Sequence[str],
    ):
        self.model_path = str(model_path)
        self.task = task if isinstance(task, YoloTask) else YoloTask(str(task).strip().lower())
        self.onnx_providers = list(onnx_providers or [])
        self.names: Dict[int, str] = {}
        self._sessions: Dict[str, object] = {}
        self.input_name: str = "images"
        self.static_batch_size: Optional[int] = None
        self.static_input_height: Optional[int] = None
        self.static_input_width: Optional[int] = None
        self.input_height: int = 640
        self.input_width: int = 640

    def _get_session(self, device: str):
        """按设备创建并缓存 InferenceSession；CUDA 请求未真正启用时显式报错以触发上层决策。"""
        prepare_onnx_runtime_dll_search()
        import onnxruntime as ort

        normalized = str(device or "cpu").strip().lower()
        use_cuda = normalized.startswith("cuda")
        device_id = int(normalized.split(":", 1)[1]) if ":" in normalized else 0
        cache_key = f"cuda:{device_id}" if use_cuda else "cpu"
        if cache_key in self._sessions:
            return self._sessions[cache_key]

        if use_cuda:
            if "CUDAExecutionProvider" not in self.onnx_providers:
                raise RuntimeError("ONNX Runtime does not provide CUDAExecutionProvider.")
            providers = [("CUDAExecutionProvider", {"device_id": device_id}), "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        session_options = ort.SessionOptions()
        session_options.log_severity_level = 4  # 仅输出 Fatal，避免污染控制台或 JSON stdout。
        with contextlib.redirect_stdout(io.StringIO()):
            session = ort.InferenceSession(
                self.model_path,
                sess_options=session_options,
                providers=providers,
            )

        actual_providers = session.get_providers()
        if use_cuda and "CUDAExecutionProvider" not in actual_providers:
            raise RuntimeError(
                f"CUDA requested but ONNX Runtime initialized without CUDAExecutionProvider "
                f"(actual={actual_providers})."
            )

        self._sessions[cache_key] = session
        input_info = session.get_inputs()[0]
        self.input_name = input_info.name
        shape = input_info.shape
        if len(shape) == 4:
            if isinstance(shape[0], int) and shape[0] > 0:
                self.static_batch_size = int(shape[0])
            if isinstance(shape[2], int) and shape[2] > 0 and isinstance(shape[3], int) and shape[3] > 0:
                self.static_input_height = int(shape[2])
                self.static_input_width = int(shape[3])
                self.input_height = int(shape[2])
                self.input_width = int(shape[3])
        if not self.names:
            try:
                self.names = _parse_metadata_names(session.get_modelmeta().custom_metadata_map)
            except Exception:
                self.names = {}
        return session

    def _resolve_tensor_hw(self, sources: Sequence[np.ndarray]) -> Tuple[int, int]:
        if self.static_input_height is not None and self.static_input_width is not None:
            return self.static_input_height, self.static_input_width
        first = np.asarray(sources[0])
        if first.ndim >= 2:
            return int(first.shape[0]), int(first.shape[1])
        return self.input_height, self.input_width

    @staticmethod
    def _write_chw_input(
        image: np.ndarray,
        target_chw: np.ndarray,
        tensor_height: int,
        tensor_width: int,
    ) -> Tuple[float, float]:
        """将单张 BGR/灰度内存图直接写入 CHW float32 RGB 归一化缓冲，返回输出坐标回映射比例。"""
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError("ONNX input image must be HWC 3-channel BGR or 2D grayscale array.")

        src_h, src_w = int(arr.shape[0]), int(arr.shape[1])
        if src_h != tensor_height or src_w != tensor_width:
            arr = cv2.resize(arr, (tensor_width, tensor_height), interpolation=cv2.INTER_LINEAR)
            scale_back_x = src_w / float(tensor_width)
            scale_back_y = src_h / float(tensor_height)
        else:
            scale_back_x = 1.0
            scale_back_y = 1.0

        blue, green, red = cv2.split(arr)
        divisor = np.float32(255.0)
        np.divide(red, divisor, out=target_chw[0])
        np.divide(green, divisor, out=target_chw[1])
        np.divide(blue, divisor, out=target_chw[2])
        return scale_back_x, scale_back_y

    def prepare_batch_input(
        self,
        sources: Sequence[np.ndarray],
        tensor_height: Optional[int] = None,
        tensor_width: Optional[int] = None,
    ) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
        """构造连续的 NCHW float32 RGB 批量输入张量，并返回每张图的内部缩放回映射比例。"""
        if not isinstance(sources, (list, tuple)) or len(sources) == 0:
            raise ValueError("ONNX batch sources cannot be empty.")

        default_h, default_w = self._resolve_tensor_hw(sources)
        target_h = int(tensor_height) if tensor_height is not None else default_h
        target_w = int(tensor_width) if tensor_width is not None else default_w
        batch_input = np.empty((len(sources), 3, target_h, target_w), dtype=np.float32)
        scale_backs: List[Tuple[float, float]] = []
        for index, source in enumerate(sources):
            scale_backs.append(self._write_chw_input(source, batch_input[index], target_h, target_w))
        return batch_input, scale_backs

    @staticmethod
    def _mask_polygon(
        coefficients: np.ndarray,
        prototype: np.ndarray,
        box_xyxy: Sequence[float],
        tensor_width: int,
        tensor_height: int,
        scale_back_x: float,
        scale_back_y: float,
    ) -> np.ndarray:
        """按 YOLO 分割掩码系数解码二值区域并提取最大外轮廓。"""
        mask_h, mask_w = prototype.shape[1:]
        mask_logits = np.asarray(coefficients, dtype=np.float32).dot(
            prototype.reshape(prototype.shape[0], -1)
        )
        mask = _sigmoid(mask_logits).reshape(mask_h, mask_w)
        mask = cv2.resize(mask, (tensor_width, tensor_height), interpolation=cv2.INTER_LINEAR)
        binary = (mask > 0.5).astype(np.uint8)

        x1, y1, x2, y2 = (int(round(v)) for v in box_xyxy)
        x1 = max(0, min(tensor_width, x1))
        y1 = max(0, min(tensor_height, y1))
        x2 = max(0, min(tensor_width, x2))
        y2 = max(0, min(tensor_height, y2))

        cropped = np.zeros_like(binary)
        if x2 > x1 and y2 > y1:
            cropped[y1:y2, x1:x2] = binary[y1:y2, x1:x2]
        contours, _ = cv2.findContours(cropped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return np.empty((0, 2), dtype=np.float32)
        largest = max(contours, key=cv2.contourArea)
        points = largest.reshape(-1, 2).astype(np.float32)
        if scale_back_x != 1.0 or scale_back_y != 1.0:
            points[:, 0] *= float(scale_back_x)
            points[:, 1] *= float(scale_back_y)
        return points

    def _decode_non_end2end_detect(
        self,
        raw_output: np.ndarray,
        confidence_threshold: float,
        iou_threshold: float,
        scale_back_x: float,
        scale_back_y: float,
    ) -> _OnnxResult:
        """兼容非端到端 YOLO 检测导出格式 ``(4 + nc, num_anchors)``。"""
        preds = raw_output.T  # (num_anchors, 4 + nc)
        boxes_cxcywh = preds[:, :4]
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(preds.shape[0]), class_ids]
        keep = confidences >= float(confidence_threshold)
        if not np.any(keep):
            return _OnnxResult(self.names, [], None)

        boxes_cxcywh = boxes_cxcywh[keep]
        class_ids = class_ids[keep]
        confidences = confidences[keep]

        # OpenCV NMSBoxes 接收 [x, y, w, h]
        xywh_for_nms = np.column_stack([
            boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] * 0.5,
            boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] * 0.5,
            boxes_cxcywh[:, 2],
            boxes_cxcywh[:, 3],
        ]).tolist()
        indices = cv2.dnn.NMSBoxes(
            xywh_for_nms,
            confidences.astype(float).tolist(),
            float(confidence_threshold),
            float(iou_threshold),
        )
        items: List[_OnnxBoxItem] = []
        if len(indices) > 0:
            flat_indices = np.asarray(indices).reshape(-1)
            for idx in flat_indices:
                cx, cy, w, h = boxes_cxcywh[idx]
                x1 = float(cx - w * 0.5) * scale_back_x
                y1 = float(cy - h * 0.5) * scale_back_y
                x2 = float(cx + w * 0.5) * scale_back_x
                y2 = float(cy + h * 0.5) * scale_back_y
                items.append(_OnnxBoxItem([x1, y1, x2, y2], float(confidences[idx]), int(class_ids[idx])))
        return _OnnxResult(self.names, items, None)

    def _decode_one(
        self,
        detections: np.ndarray,
        prototype: Optional[np.ndarray],
        confidence_threshold: float,
        iou_threshold: float,
        tensor_width: int,
        tensor_height: int,
        scale_back_x: float,
        scale_back_y: float,
    ) -> _OnnxResult:
        """解析 batch 中的单张检测、分割或旋转框输出。"""
        detections = np.asarray(detections)
        names = self.names or {}

        if self.task is YoloTask.OBB:
            # YOLO26-OBB 默认 end2end 导出格式为 (max_det, 7)：[cx, cy, w, h, conf, cls, angle_rad]。
            if detections.ndim != 2 or detections.shape[1] < 7:
                raise RuntimeError(
                    f"Unsupported ONNX OBB output shape: {tuple(detections.shape)}, expected (N, >=7)."
                )
            xywhr_rows = []
            corners_rows = []
            conf_rows = []
            cls_rows = []
            for row in detections:
                confidence = float(row[4])
                if not math.isfinite(confidence) or confidence < float(confidence_threshold):
                    continue
                cx, cy, w, h, angle_rad = (
                    float(row[0]),
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    float(row[6]),
                )
                if not all(math.isfinite(v) for v in (cx, cy, w, h, angle_rad)):
                    continue
                if w <= 0.0 or h <= 0.0:
                    continue
                class_id = int(round(float(row[5])))
                pts = xywhr_to_corners(cx, cy, w, h, angle_rad)
                if scale_back_x != 1.0 or scale_back_y != 1.0:
                    scaled_corners = [[pt.x * scale_back_x, pt.y * scale_back_y] for pt in pts]
                    # 仅在内部拉伸缩放时重新计算缩放后几何
                    p0, p1, p2, p3 = scaled_corners
                    rcx = (p0[0] + p1[0] + p2[0] + p3[0]) * 0.25
                    rcy = (p0[1] + p1[1] + p2[1] + p3[1]) * 0.25
                    v1x = (p0[0] + p1[0] - p2[0] - p3[0]) * 0.5
                    v1y = (p0[1] + p1[1] - p2[1] - p3[1]) * 0.5
                    v2x = (p0[0] + p3[0] - p1[0] - p2[0]) * 0.5
                    v2y = (p0[1] + p3[1] - p1[1] - p2[1]) * 0.5
                    xywhr_rows.append([rcx, rcy, math.hypot(v1x, v1y), math.hypot(v2x, v2y), math.atan2(v1y, v1x)])
                    corners_rows.append(scaled_corners)
                else:
                    xywhr_rows.append([cx, cy, w, h, angle_rad])
                    corners_rows.append([[pt.x, pt.y] for pt in pts])
                conf_rows.append(confidence)
                cls_rows.append(float(class_id))
            return _OnnxResult(names, [], None, obb=_OnnxObb(xywhr_rows, corners_rows, conf_rows, cls_rows))

        if detections.ndim != 2:
            raise RuntimeError(f"Unsupported ONNX detection output shape: {tuple(detections.shape)}.")

        # 兼容非 end2end 标准检测格式 (4 + nc, num_anchors)
        if (
            self.task is YoloTask.DETECT
            and detections.shape[1] != 6
            and detections.shape[0] >= 5
            and detections.shape[1] > detections.shape[0]
        ):
            return self._decode_non_end2end_detect(
                detections,
                confidence_threshold,
                iou_threshold,
                scale_back_x,
                scale_back_y,
            )

        if detections.shape[1] < 6:
            raise RuntimeError(f"Unsupported ONNX detection output shape: {tuple(detections.shape)}.")

        boxes: List[_OnnxBoxItem] = []
        polygons: Optional[List[np.ndarray]] = [] if self.task is YoloTask.SEGMENT else None
        proto_arr = np.asarray(prototype) if prototype is not None else None

        for row in detections:
            confidence = float(row[4])
            if not math.isfinite(confidence) or confidence < float(confidence_threshold):
                continue
            x1, y1, x2, y2 = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                continue
            class_id = int(round(float(row[5])))
            scaled_box = [
                x1 * scale_back_x,
                y1 * scale_back_y,
                x2 * scale_back_x,
                y2 * scale_back_y,
            ]
            boxes.append(_OnnxBoxItem(scaled_box, confidence, class_id))
            if polygons is not None:
                if proto_arr is not None and row.shape[0] >= 6 + proto_arr.shape[0]:
                    polygons.append(
                        self._mask_polygon(
                            row[6 : 6 + proto_arr.shape[0]],
                            proto_arr,
                            [x1, y1, x2, y2],
                            tensor_width,
                            tensor_height,
                            scale_back_x,
                            scale_back_y,
                        )
                    )
                else:
                    polygons.append(np.empty((0, 2), dtype=np.float32))

        return _OnnxResult(names, boxes, polygons)

    def _predict_batch(
        self,
        sources: Sequence[np.ndarray],
        device: str,
        confidence_threshold: float,
        iou_threshold: float,
        preprocessed_batch: Optional[np.ndarray] = None,
    ) -> List[_OnnxResult]:
        session = self._get_session(device)
        batch_len = len(sources)
        if self.static_batch_size is not None and self.static_batch_size != batch_len:
            raise ValueError(
                f"ONNX model has fixed batch size {self.static_batch_size}, got batch size {batch_len}."
            )

        preprocess_start = time.perf_counter()
        tensor_h, tensor_w = self._resolve_tensor_hw(sources)
        expected_shape = (batch_len, 3, tensor_h, tensor_w)

        if (
            isinstance(preprocessed_batch, np.ndarray)
            and preprocessed_batch.dtype == np.float32
            and preprocessed_batch.shape == expected_shape
        ):
            batch_input = np.ascontiguousarray(preprocessed_batch)
            scale_backs = [
                (
                    np.asarray(src).shape[1] / float(tensor_w),
                    np.asarray(src).shape[0] / float(tensor_h),
                )
                for src in sources
            ]
        else:
            batch_input, scale_backs = self.prepare_batch_input(sources, tensor_h, tensor_w)
        preprocess_ms = round((time.perf_counter() - preprocess_start) * 1000.0, 3)

        inference_start = time.perf_counter()
        outputs = session.run(None, {self.input_name: batch_input})
        inference_ms = round((time.perf_counter() - inference_start) * 1000.0, 3)

        postprocess_start = time.perf_counter()
        detections_batch = np.asarray(outputs[0])
        if detections_batch.ndim == 2 and batch_len == 1:
            detections_batch = detections_batch[None]
        if detections_batch.ndim != 3 or detections_batch.shape[0] != batch_len:
            raise RuntimeError(
                f"ONNX batch output shape mismatch: output={tuple(detections_batch.shape)}, batch={batch_len}."
            )

        prototype_batch = None
        if self.task is YoloTask.SEGMENT and len(outputs) > 1:
            prototype_batch = np.asarray(outputs[1])
            if prototype_batch.ndim == 3 and batch_len == 1:
                prototype_batch = prototype_batch[None]
            if prototype_batch.ndim != 4 or prototype_batch.shape[0] != batch_len:
                raise RuntimeError(
                    f"ONNX segment proto shape mismatch: output={tuple(prototype_batch.shape)}, batch={batch_len}."
                )

        results = [
            self._decode_one(
                detections_batch[idx],
                prototype_batch[idx] if prototype_batch is not None else None,
                confidence_threshold,
                iou_threshold,
                tensor_w,
                tensor_h,
                scale_backs[idx][0],
                scale_backs[idx][1],
            )
            for idx in range(batch_len)
        ]
        postprocess_ms = round((time.perf_counter() - postprocess_start) * 1000.0, 3)
        runtime_timing = {
            "preprocess_ms": preprocess_ms,
            "inference_ms": inference_ms,
            "postprocess_ms": postprocess_ms,
        }
        for item in results:
            item.runtime_timing = dict(runtime_timing)
        return results

    def predict(
        self,
        source=None,
        conf: float = 0.25,
        iou: float = 0.45,
        device: str = "cpu",
        verbose: bool = False,
        preprocessed_batch: Optional[np.ndarray] = None,
        **kwargs,
    ) -> List[_OnnxResult]:
        """执行单图或批量 ONNX Runtime 推理，保持与 Ultralytics ``predict`` 相同的返回列表约定。"""
        del verbose, kwargs
        if isinstance(source, (list, tuple)):
            return self._predict_batch(source, device, conf, iou, preprocessed_batch=preprocessed_batch)
        return self._predict_batch([source], device, conf, iou, preprocessed_batch=preprocessed_batch)
