# -*- coding: utf-8 -*-
"""YOLO26 独立推理库全面单元测试（基于标准库 unittest，兼容 pytest，无需真实模型/GPU）。"""

from __future__ import annotations

import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

# 允许直接从任意工作目录运行测试
_PACKAGE_PARENT = str(Path(__file__).resolve().parents[3])
if _PACKAGE_PARENT not in sys.path:
    sys.path.insert(0, _PACKAGE_PARENT)

import algo.yolo26 as yolo26
import algo.yolo26.model as yolo_model_module
import algo.yolo26.preprocess as yolo_preprocess_module
from algo.yolo26 import (
    ImageTransform,
    OnnxRuntimeBackend,
    PreprocessConfig,
    PreprocessMode,
    YoloBox,
    YoloDetection,
    YoloDevice,
    YoloInferenceConfig,
    YoloModel,
    YoloModelConfig,
    YoloObb,
    YoloPoint,
    YoloRuntime,
    YoloStatus,
    YoloTask,
    bounding_box_from_points,
    corners_to_xywhr,
    infer,
    infer_batch,
    load_model,
    merge_same_label_intersections,
    parse_result,
    prepare_image,
    prepare_models,
    prepare_onnx_batch_input,
    restore_box,
    restore_boxes,
    restore_obb_corners,
    restore_polygon,
    warmup_model,
    xywhr_to_corners,
)


def _make_fake_backend_detect_seg():
    box = SimpleNamespace(
        xyxy=np.array([[2.0, 3.0, 6.0, 5.0]], dtype=np.float32),
        cls=np.array([0.0], dtype=np.float32),
        conf=np.array([0.9], dtype=np.float32),
    )
    return SimpleNamespace(
        boxes=[box],
        names={0: "part"},
        masks=SimpleNamespace(xy=np.array([[[2.0, 3.0], [6.0, 3.0], [6.0, 5.0]]], dtype=np.float32)),
        speed={"preprocess": 0.4, "inference": 2.1, "postprocess": 0.3},
    )


class _StubUltralyticsBackend:
    """记录调用参数并支持模拟 CUDA 失败的 Ultralytics 替身。"""

    def __init__(self, fail_devices=(), result_factory=_make_fake_backend_detect_seg, print_noise=False):
        self.calls = []
        self.fail_devices = set(fail_devices)
        self.result_factory = result_factory
        self.print_noise = print_noise
        self.task = "detect"

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        if self.print_noise:
            print("Ultralytics stdout noise that must not leak!")
        if kwargs.get("device") in self.fail_devices:
            raise RuntimeError(f"Simulated device failure on {kwargs.get('device')}")
        return [self.result_factory() for _ in kwargs["source"]]


class _FakeOrtInput:
    def __init__(self, name="images", shape=None):
        self.name = name
        self.shape = shape if shape is not None else ["batch", 3, 640, 640]


class _FakeOrtSession:
    """模拟 onnxruntime.InferenceSession。"""

    def __init__(
        self,
        model_path,
        sess_options=None,
        providers=None,
        input_shape=None,
        names_meta="{0: 'chip', 1: 'wire'}",
        output_fn=None,
        actual_providers=None,
        fail_cuda=False,
    ):
        self.model_path = model_path
        self.providers_requested = list(providers or [])
        self.run_calls = []
        self._input_shape = input_shape if input_shape is not None else ["batch", 3, 640, 640]
        self._names_meta = names_meta
        self._output_fn = output_fn
        self._actual_providers = list(actual_providers) if actual_providers is not None else self._extract_names()
        if fail_cuda and any(
            (p[0] if isinstance(p, tuple) else p) == "CUDAExecutionProvider" for p in self.providers_requested
        ):
            raise RuntimeError("Simulated CUDAExecutionProvider init failure")

    def _extract_names(self):
        return [p[0] if isinstance(p, tuple) else p for p in self.providers_requested]

    def get_providers(self):
        return list(self._actual_providers)

    def get_inputs(self):
        return [_FakeOrtInput("images", self._input_shape)]

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map={"names": self._names_meta})

    def run(self, output_names, feed_dict):
        tensor = feed_dict["images"]
        self.run_calls.append(tensor.shape)
        if self._output_fn is not None:
            return self._output_fn(tensor)
        batch = tensor.shape[0]
        # 默认返回空检测 (B, 1, 6)
        return [np.zeros((batch, 1, 6), dtype=np.float32)]


def _make_fake_ort_module(
    available_providers=("CPUExecutionProvider",),
    session_kwargs=None,
):
    session_kwargs = dict(session_kwargs or {})
    created_sessions = []

    class _SessionOptions:
        log_severity_level = 2

    def _factory(model_path, sess_options=None, providers=None):
        sess = _FakeOrtSession(model_path, sess_options=sess_options, providers=providers, **session_kwargs)
        created_sessions.append(sess)
        return sess

    mod = SimpleNamespace(
        SessionOptions=_SessionOptions,
        InferenceSession=_factory,
        get_available_providers=lambda: list(available_providers),
        created_sessions=created_sessions,
    )
    return mod


class TestPreprocessAndCoordinates(unittest.TestCase):
    def test_preprocess_modes_and_exact_roundtrip_square_and_rect(self):
        source = np.zeros((3, 7, 3), dtype=np.uint8)
        for target_size in (10, (12, 8)):
            for mode in PreprocessMode:
                cfg = PreprocessConfig(mode=mode, target_size=target_size)
                processed, transform = prepare_image(source, cfg)
                expected_h = 3 if mode is PreprocessMode.NONE else cfg.target_height
                expected_w = 7 if mode is PreprocessMode.NONE else cfg.target_width
                self.assertEqual(processed.shape, (expected_h, expected_w, 3))
                self.assertFalse(np.shares_memory(source, processed))

                box = YoloBox(
                    transform.pad_left,
                    transform.pad_top,
                    transform.resized_width,
                    transform.resized_height,
                )
                restored = restore_box(box, transform)
                self.assertAlmostEqual(restored.x, 0.0, places=6)
                self.assertAlmostEqual(restored.y, 0.0, places=6)
                self.assertAlmostEqual(restored.width, 7.0, places=6)
                self.assertAlmostEqual(restored.height, 3.0, places=6)
                self.assertEqual(restore_boxes([box], transform), [restored])

                poly = np.array([[box.x, box.y], [box.x + box.width, box.y + box.height]], dtype=np.float32)
                pts = restore_polygon(poly, transform)
                self.assertAlmostEqual(pts[0].x, 0.0, places=6)
                self.assertAlmostEqual(pts[0].y, 0.0, places=6)
                self.assertAlmostEqual(pts[1].x, 7.0, places=6)
                self.assertAlmostEqual(pts[1].y, 3.0, places=6)
                self.assertEqual(restore_polygon(np.empty((0, 2)), transform), [])

    def test_clip_padding_grayscale_and_color_swap(self):
        image = np.zeros((2, 4, 3), dtype=np.uint8)
        image[:] = (10, 20, 30)
        rgb, transform = prepare_image(image, PreprocessConfig(target_size=4, convert_bgr_to_rgb=True))
        self.assertEqual(rgb[1, 0].tolist(), [30, 20, 10])
        self.assertEqual(restore_box(YoloBox(-5, -5, 20, 20), transform), YoloBox(0.0, 0.0, 4.0, 2.0))
        self.assertEqual(restore_box(YoloBox(-5, -5, 20, 20), transform, clip=False).x, -5.0)

        gray, _ = prepare_image(np.ones((2, 4), dtype=np.uint8), PreprocessConfig(target_size=4))
        self.assertEqual(gray.shape, (4, 4, 3))
        self.assertEqual(gray[1, 0].tolist(), [1, 1, 1])

        with self.assertRaises(ValueError):
            prepare_image(image, PreprocessConfig(mode=PreprocessMode.PADDING, target_size=2))


class TestObbGeometryAndPostprocess(unittest.TestCase):
    def test_xywhr_corners_roundtrip(self):
        for angle in (0.0, 0.35, -0.78, 1.25):
            corners = xywhr_to_corners(120.5, 80.25, 40.0, 20.0, angle)
            cx, cy, w, h, rad = corners_to_xywhr(corners)
            self.assertAlmostEqual(cx, 120.5, places=5)
            self.assertAlmostEqual(cy, 80.25, places=5)
            self.assertAlmostEqual(w, 40.0, places=5)
            self.assertAlmostEqual(h, 20.0, places=5)
            self.assertAlmostEqual(rad, angle, places=5)

    def test_parse_obb_with_transform_and_clipping(self):
        # 原图 200x100 -> 640x640 (scale=3.2 -> 640x320, pad_top=160)
        source = np.zeros((100, 200, 3), dtype=np.uint8)
        _, transform = prepare_image(source, PreprocessConfig(mode=PreprocessMode.RESIZE_PADDING, target_size=640))

        # 在原图 (100, 50) 处放置 w=40, h=20, angle=0.5 rad 的旋转框 -> 映射到画布
        pre_cx = 100.0 * transform.scale_x + transform.pad_left
        pre_cy = 50.0 * transform.scale_y + transform.pad_top
        pre_w = 40.0 * transform.scale_x
        pre_h = 20.0 * transform.scale_y
        pre_angle = 0.5
        pre_corners = xywhr_to_corners(pre_cx, pre_cy, pre_w, pre_h, pre_angle)
        raw_obb = SimpleNamespace(
            names={0: "chip"},
            obb=SimpleNamespace(
                xywhr=np.array([[pre_cx, pre_cy, pre_w, pre_h, pre_angle]], dtype=np.float32),
                xyxyxyxy=np.array([[[p.x, p.y] for p in pre_corners]], dtype=np.float32),
                conf=np.array([0.92], dtype=np.float32),
                cls=np.array([0.0], dtype=np.float32),
            ),
        )
        dets, segs, obbs = parse_result(raw_obb, transform, task=YoloTask.OBB, clip_obb_corners=False)
        self.assertEqual(dets, [])
        self.assertEqual(segs, [])
        self.assertEqual(len(obbs), 1)
        obb = obbs[0]
        self.assertEqual(obb.label, "chip")
        self.assertAlmostEqual(obb.cx, 100.0, places=3)
        self.assertAlmostEqual(obb.cy, 50.0, places=3)
        self.assertAlmostEqual(obb.width, 40.0, places=3)
        self.assertAlmostEqual(obb.height, 20.0, places=3)
        self.assertAlmostEqual(obb.angle_rad, 0.5, places=3)
        self.assertAlmostEqual(obb.angle_deg, math.degrees(0.5), places=3)
        self.assertEqual(obb.box, bounding_box_from_points(obb.corners))
        self.assertIsNotNone(obb.preprocessed_corners)

        # 验证 restore_obb_corners clip=True 与 False
        out_corners = [YoloPoint(-10.0, 160.0), YoloPoint(10.0, 160.0), YoloPoint(10.0, 180.0), YoloPoint(-10.0, 180.0)]
        unclipped = restore_obb_corners(out_corners, transform, clip=False)
        clipped = restore_obb_corners(out_corners, transform, clip=True)
        self.assertLess(unclipped[0].x, 0.0)
        self.assertEqual(clipped[0].x, 0.0)

    def test_parse_segments_and_merge_independence(self):
        transform = ImageTransform(4, 2, 8, 4, 0, 2, 0, 2)
        detections, segments, obbs = parse_result(_make_fake_backend_detect_seg(), transform, task=YoloTask.SEGMENT)
        self.assertEqual(obbs, [])
        self.assertEqual(detections[0].box, YoloBox(1.0, 0.5, 2.0, 1.0))
        self.assertAlmostEqual(segments[0].polygon[0].x, 1.0)

        other = replace(detections[0], confidence=0.8, box=YoloBox(2.0, 0.5, 2.0, 1.0))
        touching_only = replace(detections[0], confidence=0.7, box=YoloBox(4.0, 0.5, 1.0, 1.0))
        merged = merge_same_label_intersections([other, detections[0], touching_only])
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].box, YoloBox(2.0, 0.5, 1.0, 1.0))
        self.assertEqual(merged[0].merged_count, 2)
        self.assertEqual(segments[0].box, detections[0].box)

        # 轮廓与框数量不匹配时报错，关闭 include_segments 时跳过
        raw = _make_fake_backend_detect_seg()
        raw.masks.xy = np.empty((0, 3, 2))
        with self.assertRaises(ValueError):
            parse_result(raw, task=YoloTask.SEGMENT)
        _, skipped_segs, _ = parse_result(raw, task=YoloTask.SEGMENT, include_segments=False)
        self.assertEqual(skipped_segs, [])


class TestOnnxBackendEndToEnd(unittest.TestCase):
    def test_onnx_detect_end2end_batch_and_shared_tensor(self):
        def fake_detect_out(tensor):
            b = tensor.shape[0]
            out = np.zeros((b, 2, 6), dtype=np.float32)
            for i in range(b):
                out[i, 0] = [64.0, 64.0, 192.0, 192.0, 0.88, 0.0]
                out[i, 1] = [10.0, 10.0, 20.0, 20.0, 0.10, 1.0]  # below threshold
            return [out]

        fake_ort = _make_fake_ort_module(
            available_providers=("CPUExecutionProvider",),
            session_kwargs={"input_shape": ["batch", 3, 256, 256], "output_fn": fake_detect_out},
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_file = Path(tmp_dir) / "det.onnx"
            model_file.write_bytes(b"fake-onnx")
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                # 确保 ONNX 加载不依赖 ultralytics
                ctx = load_model(model_file, YoloModelConfig(task=YoloTask.DETECT, device=YoloDevice.CPU))
                self.assertIs(ctx.status, YoloStatus.OK)
                self.assertIs(ctx.runtime, YoloRuntime.ONNXRUNTIME)
                self.assertIsInstance(ctx.model, OnnxRuntimeBackend)

                imgs = [np.full((256, 256, 3), 120, dtype=np.uint8) for _ in range(2)]
                prep_cfg = PreprocessConfig(mode=PreprocessMode.NONE, target_size=256)
                shared_tensor, transforms, prep_ms = prepare_onnx_batch_input(ctx, imgs, prep_cfg)
                self.assertEqual(shared_tensor.shape, (2, 3, 256, 256))
                self.assertEqual(shared_tensor.dtype, np.float32)
                self.assertEqual(len(transforms), 2)
                self.assertGreaterEqual(prep_ms, 0.0)

                inf_cfg = YoloInferenceConfig(preprocess=prep_cfg, confidence_threshold=0.5)
                results = infer_batch(ctx, imgs, inf_cfg, preprocessed_batch=shared_tensor)
                self.assertEqual(len(results), 2)
                for res in results:
                    self.assertIs(res.status, YoloStatus.OK)
                    self.assertEqual(len(res.detections), 1)
                    self.assertEqual(res.detections[0].label, "chip")
                    self.assertEqual(res.detections[0].box, YoloBox(64.0, 64.0, 128.0, 128.0))
                    self.assertEqual(res.timing.batch_size, 2)
                # 确认 batch=2 只触发一次 session.run
                self.assertEqual(fake_ort.created_sessions[0].run_calls, [(2, 3, 256, 256)])

    def test_onnx_segment_end2end_mask_contour_extraction(self):
        def fake_seg_out(tensor):
            b = tensor.shape[0]
            nm = 4
            det = np.zeros((b, 1, 6 + nm), dtype=np.float32)
            det[:, 0, :6] = [40.0, 40.0, 120.0, 120.0, 0.95, 1.0]
            det[:, 0, 6] = 10.0  # 激活第 0 个 proto 通道
            proto = np.full((b, nm, 32, 32), -10.0, dtype=np.float32)
            # 在 32x32 原型图中心区域（对应 160x160 下的 [40:120, 40:120]）设为正值
            proto[:, 0, 8:24, 8:24] = 10.0
            return [det, proto]

        fake_ort = _make_fake_ort_module(
            available_providers=("CPUExecutionProvider",),
            session_kwargs={"input_shape": ["batch", 3, 160, 160], "output_fn": fake_seg_out},
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_file = Path(tmp_dir) / "seg.onnx"
            model_file.write_bytes(b"fake-onnx")
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                ctx = load_model(model_file, YoloModelConfig(task=YoloTask.SEGMENT, device=YoloDevice.CPU))
                img = np.zeros((160, 160, 3), dtype=np.uint8)
                res = infer(
                    ctx,
                    img,
                    YoloInferenceConfig(
                        preprocess=PreprocessConfig(mode=PreprocessMode.NONE, target_size=160),
                        confidence_threshold=0.5,
                    ),
                )
                self.assertIs(res.status, YoloStatus.OK)
                self.assertEqual(len(res.detections), 1)
                self.assertEqual(len(res.segments), 1)
                self.assertEqual(res.segments[0].label, "wire")
                self.assertGreaterEqual(len(res.segments[0].polygon), 4)
                xs = [p.x for p in res.segments[0].polygon]
                ys = [p.y for p in res.segments[0].polygon]
                self.assertGreaterEqual(min(xs), 38.0)
                self.assertLessEqual(max(xs), 122.0)
                self.assertGreaterEqual(min(ys), 38.0)
                self.assertLessEqual(max(ys), 122.0)

    def test_onnx_obb_end2end_and_internal_resize_rescaling(self):
        def fake_obb_out(tensor):
            b = tensor.shape[0]
            # 构造有效旋转框 + 1 个 NaN 无效行 + 1 个零宽度无效行
            out = np.array(
                [[
                    [100.0, 80.0, 40.0, 20.0, 0.91, 0.0, 0.25],
                    [float("nan"), 10.0, 10.0, 10.0, 0.99, 0.0, 0.0],
                    [50.0, 50.0, 0.0, 10.0, 0.99, 0.0, 0.0],
                ]] * b,
                dtype=np.float32,
            )
            return [out]

        fake_ort = _make_fake_ort_module(
            available_providers=("CPUExecutionProvider",),
            session_kwargs={"input_shape": ["batch", 3, 200, 200], "output_fn": fake_obb_out},
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_file = Path(tmp_dir) / "obb.onnx"
            model_file.write_bytes(b"fake-onnx")
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                ctx = load_model(model_file, YoloModelConfig(task=YoloTask.OBB, device=YoloDevice.CPU))
                # 使用 PreprocessMode.NONE 传入 400x400 图像到静态 200x200 模型，验证内部缩放自动回映射 (x2)
                img = np.zeros((400, 400, 3), dtype=np.uint8)
                res = infer(
                    ctx,
                    img,
                    YoloInferenceConfig(preprocess=PreprocessConfig(mode=PreprocessMode.NONE, target_size=200)),
                )
                self.assertIs(res.status, YoloStatus.OK)
                self.assertEqual(len(res.obbs), 1)
                obb = res.obbs[0]
                self.assertEqual(obb.label, "chip")
                self.assertAlmostEqual(obb.cx, 200.0, places=3)
                self.assertAlmostEqual(obb.cy, 160.0, places=3)
                self.assertAlmostEqual(obb.width, 80.0, places=3)
                self.assertAlmostEqual(obb.height, 40.0, places=3)
                self.assertAlmostEqual(obb.angle_rad, 0.25, places=3)

    def test_onnx_non_end2end_detect_fallback_with_nms(self):
        def fake_raw_detect(tensor):
            # (B, 4 + 2, 10): 构造 2 个重叠候选框，检验 NMS 抑制
            b = tensor.shape[0]
            out = np.zeros((b, 6, 10), dtype=np.float32)
            out[:, :, 0] = [100.0, 100.0, 40.0, 40.0, 0.92, 0.05]
            out[:, :, 1] = [102.0, 101.0, 40.0, 40.0, 0.80, 0.05]  # 高度重叠应被 NMS 抑制
            out[:, :, 2] = [200.0, 200.0, 20.0, 20.0, 0.05, 0.85]  # 另一类别保留
            return [out]

        fake_ort = _make_fake_ort_module(
            available_providers=("CPUExecutionProvider",),
            session_kwargs={"input_shape": ["batch", 3, 320, 320], "output_fn": fake_raw_detect},
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_file = Path(tmp_dir) / "raw_det.onnx"
            model_file.write_bytes(b"fake-onnx")
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                ctx = load_model(model_file, YoloModelConfig(task=YoloTask.DETECT, device=YoloDevice.CPU))
                res = infer(
                    ctx,
                    np.zeros((320, 320, 3), dtype=np.uint8),
                    YoloInferenceConfig(
                        preprocess=PreprocessConfig(mode=PreprocessMode.NONE, target_size=320),
                        confidence_threshold=0.5,
                        iou_threshold=0.45,
                    ),
                )
                self.assertIs(res.status, YoloStatus.OK)
                self.assertEqual(len(res.detections), 2)
                labels = {d.label for d in res.detections}
                self.assertEqual(labels, {"chip", "wire"})


class TestWarmupFallbackAndLoading(unittest.TestCase):
    def test_onnx_cuda_fallback_and_strict_mode(self):
        fake_ort = _make_fake_ort_module(
            available_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
            session_kwargs={"input_shape": ["batch", 3, 64, 64], "fail_cuda": True},
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_file = Path(tmp_dir) / "det.onnx"
            model_file.write_bytes(b"fake-onnx")
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                # fallback_to_cpu=True：CUDA 失败后平滑回退 CPU，并完成多 batch 预热
                ctx = load_model(
                    model_file,
                    YoloModelConfig(
                        task=YoloTask.DETECT,
                        device=YoloDevice.CUDA,
                        fallback_to_cpu=True,
                        warmup_batch_sizes=(1, 2, 3),
                        warmup_size=64,
                    ),
                )
                warm = warmup_model(ctx)
                self.assertIs(warm.status, YoloStatus.OK)
                self.assertEqual(warm.device, "cpu")
                self.assertTrue(warm.fallback)
                self.assertEqual(warm.warmed_batch_sizes, [1, 2, 3])
                self.assertTrue(warm.batch_inference_available)
                self.assertEqual(ctx.active_device, "cpu")

                # fallback_to_cpu=False：严格模式，CUDA 失败直接返回 ERROR
                strict_ctx = load_model(
                    model_file,
                    YoloModelConfig(
                        task=YoloTask.DETECT,
                        device=YoloDevice.CUDA,
                        fallback_to_cpu=False,
                        warmup_size=64,
                    ),
                )
                strict_warm = warmup_model(strict_ctx)
                self.assertIs(strict_warm.status, YoloStatus.ERROR)
                self.assertFalse(strict_warm.fallback)

    def test_static_batch_onnx_warmup_keeps_single_image_ok(self):
        fake_ort = _make_fake_ort_module(
            available_providers=("CPUExecutionProvider",),
            session_kwargs={"input_shape": [1, 3, 64, 64]},  # 固定 batch=1
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_file = Path(tmp_dir) / "static.onnx"
            model_file.write_bytes(b"fake-onnx")
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                ctx = load_model(
                    model_file,
                    YoloModelConfig(
                        device=YoloDevice.CPU,
                        warmup_on_load=True,
                        warmup_batch_sizes=(1, 2, 3),
                        warmup_size=64,
                    ),
                )
                self.assertIs(ctx.status, YoloStatus.OK)
                self.assertTrue(ctx.warmed_up)
                self.assertEqual(ctx.warmup_result.warmed_batch_sizes, [1])
                self.assertFalse(ctx.warmup_result.batch_inference_available)
                self.assertIn("2", ctx.warmup_result.batch_message)

                # 请求 batch=2 时返回逐图 ERROR 而非崩溃
                batch_res = infer_batch(ctx, [np.zeros((64, 64, 3), dtype=np.uint8)] * 2)
                self.assertEqual(len(batch_res), 2)
                self.assertTrue(all(r.status is YoloStatus.ERROR for r in batch_res))

    def test_first_infer_auto_fallback_and_stdout_redirection(self):
        backend = _StubUltralyticsBackend(fail_devices={"cuda:0"}, print_noise=True)
        ctx = YoloModel(
            model_path="model.pt",
            config=YoloModelConfig(
                task=YoloTask.DETECT,
                device=YoloDevice.CUDA,
                fallback_to_cpu=True,
                redirect_stdout_to_stderr=True,
            ),
            runtime=YoloRuntime.ULTRALYTICS,
            model_format="pt",
            model=backend,
            status=YoloStatus.OK,
        )
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        captured_stdout = io.StringIO()
        with redirect_stdout(captured_stdout):
            res = infer(ctx, image, YoloInferenceConfig(preprocess=PreprocessConfig(target_size=16)))
        self.assertIs(res.status, YoloStatus.OK)
        self.assertEqual(ctx.active_device, "cpu")
        self.assertEqual(captured_stdout.getvalue(), "")
        # 第一次尝试 cuda:0 失败后回退 cpu，第二次推理应直接走锁定的 cpu
        self.assertEqual([c["device"] for c in backend.calls], ["cuda:0", "cpu"])
        infer(ctx, image, YoloInferenceConfig(preprocess=PreprocessConfig(target_size=16)))
        self.assertEqual([c["device"] for c in backend.calls], ["cuda:0", "cpu", "cpu"])

    def test_pt_loading_task_mismatch_and_prepare_models(self):
        calls = []

        def fake_yolo(path, task):
            calls.append((path, task))
            return _StubUltralyticsBackend()

        with tempfile.TemporaryDirectory() as tmp_dir:
            pt_file = Path(tmp_dir) / "model.pt"
            self.assertIs(load_model(pt_file).status, YoloStatus.ERROR)
            self.assertEqual(calls, [])

            pt_file.write_bytes(b"stub-pt")
            with mock.patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=fake_yolo)}):
                ok_ctx = load_model(pt_file, YoloModelConfig(task=YoloTask.DETECT, device=YoloDevice.CPU))
                self.assertIs(ok_ctx.status, YoloStatus.OK)
                self.assertIs(ok_ctx.runtime, YoloRuntime.ULTRALYTICS)

                bad_ctx = load_model(pt_file, YoloModelConfig(task=YoloTask.SEGMENT, device=YoloDevice.CPU))
                self.assertIs(bad_ctx.status, YoloStatus.ERROR)
                self.assertIn("does not match", bad_ctx.message)

                warm_list = prepare_models([ok_ctx, None, bad_ctx], warmup_size=32)
                self.assertEqual(len(warm_list), 2)
                self.assertIs(warm_list[0].status, YoloStatus.OK)
                self.assertIs(warm_list[1].status, YoloStatus.ERROR)


class TestContractAndValidation(unittest.TestCase):
    def test_single_batch_bgr_contract_and_json_snapshot(self):
        backend = _StubUltralyticsBackend()
        ctx = YoloModel(
            model_path="model.pt",
            config=YoloModelConfig(device=YoloDevice.CPU),
            runtime=YoloRuntime.ULTRALYTICS,
            model_format="pt",
            model=backend,
            status=YoloStatus.OK,
        )
        image = np.zeros((2, 4, 3), dtype=np.uint8)
        image[:] = (10, 20, 30)
        original = image.copy()

        for rgb in (False, True):
            cfg = YoloInferenceConfig(
                preprocess=PreprocessConfig(target_size=8, convert_bgr_to_rgb=rgb),
                confidence_threshold=0.6,
                merge_same_label=True,
            )
            single = infer(ctx, image, cfg)
            batch = infer_batch(ctx, [image, image.copy()], cfg)
            self.assertIs(single.status, YoloStatus.OK)
            self.assertEqual(single.detections, batch[0].detections)
            self.assertEqual(batch[0].detections, batch[1].detections)
            self.assertTrue(single.raw_detections)
            self.assertEqual(single.timing.batch_size, 1)
            self.assertEqual(batch[0].timing.batch_size, 2)
            # 后端始终收到 BGR 顺序，不会因为 convert_bgr_to_rgb=True 而重复换色
            self.assertEqual(backend.calls[-1]["source"][0][2, 0].tolist(), [10, 20, 30])
            self.assertTrue(np.array_equal(image, original))

            serialized = json.loads(json.dumps(single.to_dict()))
            self.assertEqual(serialized["status"], "Ok")
            self.assertEqual(serialized["task"], "detect")
            self.assertNotIn("image_path", serialized)

    def test_input_and_config_validation(self):
        backend = _StubUltralyticsBackend()
        ctx = YoloModel("model.pt", YoloModelConfig(device=YoloDevice.CPU), YoloRuntime.ULTRALYTICS, "pt", backend, YoloStatus.OK)
        self.assertEqual(infer_batch(ctx, []), [])
        for bad_img in ("image.png", None, np.zeros((4, 4), dtype=np.float32)):
            with self.assertRaises(ValueError):
                infer(ctx, bad_img)
        with self.assertRaises(TypeError):
            infer_batch(ctx, np.zeros((4, 4), dtype=np.uint8))
        self.assertEqual(backend.calls, [])

        invalid_cases = [
            (YoloModelConfig, {"task": "detect"}, TypeError),
            (YoloModelConfig, {"device": "cpu"}, TypeError),
            (YoloModelConfig, {"runtime": "onnxruntime"}, TypeError),
            (YoloModelConfig, {"gpu_index": -1}, ValueError),
            (YoloModelConfig, {"warmup_batch_sizes": ()}, TypeError),
            (YoloModelConfig, {"warmup_batch_sizes": (0,)}, ValueError),
            (PreprocessConfig, {"mode": "padding"}, TypeError),
            (PreprocessConfig, {"target_size": 0}, ValueError),
            (PreprocessConfig, {"target_size": True}, TypeError),
            (PreprocessConfig, {"target_size": (640,)}, ValueError),
            (PreprocessConfig, {"padding_color": (0, 0, 256)}, ValueError),
            (PreprocessConfig, {"convert_bgr_to_rgb": 1}, TypeError),
            (YoloInferenceConfig, {"confidence_threshold": 2.0}, ValueError),
            (YoloInferenceConfig, {"iou_threshold": float("nan")}, ValueError),
            (YoloInferenceConfig, {"preprocess": {}}, TypeError),
            (YoloInferenceConfig, {"merge_same_label": 1}, TypeError),
            (YoloInferenceConfig, {"clip_obb_corners": "no"}, TypeError),
        ]
        for factory, kwargs, expected_err in invalid_cases:
            with self.assertRaises(expected_err):
                factory(**kwargs)

    def test_module_boundaries(self):
        self.assertFalse(hasattr(yolo26, "load_image"))
        self.assertFalse(hasattr(yolo_preprocess_module, "restore_box"))
        self.assertEqual(restore_box.__module__, "algo.yolo26.postprocess")
        self.assertEqual(load_model.__module__, "algo.yolo26.model")
        self.assertEqual(infer.__module__, "algo.yolo26.model")
        self.assertEqual(warmup_model.__module__, "algo.yolo26.model")
        # 独立包不应依赖 imageTool 的 core/gui 模块
        self.assertNotIn("core", sys.modules)
        self.assertNotIn("gui", sys.modules)


if __name__ == "__main__":
    unittest.main()
