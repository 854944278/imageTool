# YOLO26 独立通用推理库 (`algo.yolo26`)

`yolo26` 是一个独立、可直接整包复制到其他 Python 工程复用的 YOLO26 推理算子库，不依赖业务配方、标签规则、OK/NG 判定或任何 GUI 框架。

它整合了 `MV_Demo` 的强类型枚举/结构体架构与 `PIC-C13` 的产线级推理能力：

- **三任务全覆盖**：目标检测 (`YoloTask.DETECT`)、实例分割 (`YoloTask.SEGMENT`)、旋转框检测 (`YoloTask.OBB`)。
- **双后端按需运行**：
  - `.onnx` 默认走**原生 ONNX Runtime**（`YoloRuntime.ONNXRUNTIME`），**无需安装 `ultralytics` 或 `torch`**，轻量且易于 PyInstaller 打包。
  - `.pt` 按需延迟导入 **Ultralytics**（`YoloRuntime.ULTRALYTICS`），未安装时不影响 `.onnx` 模型推理。
- **预热与设备回退**：支持显式 `warmup_model()` / `prepare_models()`、动态 ONNX 多 batch 预热（如 `(1, 2, 3)`）、Windows Conda CUDA DLL 自动检索、CUDA 失败自动回退 CPU（也可通过 `fallback_to_cpu=False` 切换为严格报错模式）。
- **精确坐标与纯净边界**：仅接收内存 `uint8` 灰度/BGR NumPy 图像；支持方图或 `(width, height)` 画布；使用实际取整后的 `scale_x / scale_y` 还原检测框、分割轮廓与 OBB 旋转角点/中心/宽高/角度；支持多模型共享 ONNX NCHW 批量输入张量与分阶段耗时统计。

---

## 目录结构

```text
yolo26/
├── __init__.py               # 统一公开导出
├── types.py                  # 枚举、只读配置、变换记录与结果结构
├── preprocess.py             # 内存图像缩放、补边与通道转换（不读图、不还原坐标）
├── postprocess.py            # 统一结果解析（Detect/Segment/OBB）、坐标逆变换与交集框合并
├── onnx_backend.py           # 原生 ONNX Runtime 后端（YOLO26 end2end Detect/Segment/OBB + 兼容常规检测）
├── model.py                  # 模型加载、显式预热/设备回退、单图与批量推理入口
├── README.md                 # 本使用文档
├── examples/
│   ├── common_output.py      # 示例共用的绘图（框/轮廓/旋转框）、PNG/JSON 保存与可选预览
│   ├── detect_example.py     # 目标检测示例
│   ├── segment_example.py    # 实例分割示例
│   └── obb_example.py        # 旋转框（OBB）检测示例
└── tests/
    └── test_yolo26.py        # 无需真实模型/GPU 的全覆盖单元测试
```

---

## 快速上手

### 1. 目标检测 / 实例分割 / 旋转框单图推理

```python
import cv2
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

# 1) 加载本地模型（.onnx 自动走原生 ONNX Runtime，.pt 自动走 Ultralytics）
model = load_model(
    r"D:\models\chip-obb.onnx",
    YoloModelConfig(
        task=YoloTask.OBB,          # 可选 YoloTask.DETECT / SEGMENT / OBB
        device=YoloDevice.AUTO,     # AUTO 优先 CUDA，失败或不可用回退 CPU
        gpu_index=0,
        fallback_to_cpu=True,       # 设为 False 时指定 CUDA 失败直接报错
        warmup_batch_sizes=(1, 2, 3),
    ),
)
if model.status is not YoloStatus.OK:
    raise RuntimeError(model.message)

# 2) 可选：启动时显式预热并锁定运行设备（产线推荐）
warmup = warmup_model(model)
if warmup.status is not YoloStatus.OK:
    raise RuntimeError(warmup.message)

# 3) 传入内存中的 uint8 灰度图或 BGR 三通道数组
image = cv2.imread(r"D:\images\part.png", cv2.IMREAD_COLOR)
infer_cfg = YoloInferenceConfig(
    preprocess=PreprocessConfig(
        mode=PreprocessMode.RESIZE_PADDING,  # 也支持 PADDING / NONE
        target_size=640,                     # 支持 int 方图或 (width, height)
    ),
    confidence_threshold=0.25,
    iou_threshold=0.45,
)

result = infer(model, image, infer_cfg)
if result.status is not YoloStatus.OK:
    raise RuntimeError(result.message)

# Detect -> result.detections
# Segment -> result.detections + result.segments
# OBB -> result.obbs
for obb in result.obbs:
    print(obb.label, obb.confidence, obb.cx, obb.cy, obb.width, obb.height, obb.angle_deg)

# 序列化为 JSON 兼容字典（枚举自动转稳定字符串）
payload = result.to_dict()
```

### 2. 批量推理与多 ONNX 模型共享预处理张量

当同一组 640×640 裁图需要连续送入多个 ONNX 模型（例如检测 + 分割 + OBB）时，可先构造一次 NCHW float32 张量再复用：

```python
from algo.yolo26 import (
    PreprocessConfig,
    PreprocessMode,
    YoloInferenceConfig,
    infer_batch,
    prepare_models,
    prepare_onnx_batch_input,
)

# 启动时独立预热多个模型（单个模型回退 CPU 不影响其他模型）
warmup_results = prepare_models([det_model, seg_model, obb_model])

prep_cfg = PreprocessConfig(mode=PreprocessMode.NONE, target_size=640)
shared_tensor, transforms, prep_ms = prepare_onnx_batch_input(det_model, roi_images, prep_cfg)

cfg = YoloInferenceConfig(preprocess=prep_cfg, confidence_threshold=0.25)
det_results = infer_batch(det_model, roi_images, cfg, preprocessed_batch=shared_tensor)
seg_results = infer_batch(seg_model, roi_images, cfg, preprocessed_batch=shared_tensor)
obb_results = infer_batch(obb_model, roi_images, cfg, preprocessed_batch=shared_tensor)
```

---

## 模块职责与关键约定

| 模块 | 公开能力 |
| :--- | :--- |
| `types.py` | `YoloTask`、`YoloDevice`、`YoloRuntime`、`PreprocessMode`、`YoloStatus` 及所有只读配置/结果结构体 |
| `preprocess.py` | `prepare_image(image, PreprocessConfig)`，返回 `(processed_image, ImageTransform)` |
| `postprocess.py` | `parse_result`、`restore_box/restore_boxes/restore_polygon/restore_obb_corners`、`xywhr_to_corners`、`corners_to_xywhr`、`bounding_box_from_points`、`merge_same_label_intersections` |
| `onnx_backend.py` | `OnnxRuntimeBackend`、`get_available_onnx_providers`、`prepare_onnx_runtime_dll_search` |
| `model.py` | `YoloModel`、`load_model`、`warmup_model`、`prepare_models`、`prepare_onnx_batch_input`、`infer`、`infer_batch` |

### 坐标与后处理说明

1. **所有输出坐标均相对于本次传入 `infer` / `infer_batch` 的图像**。如果上游传入的是裁剪 ROI，结果也在 ROI 坐标系下，不自动叠加相机整图偏移。
2. **精确逆变换**：`ImageTransform` 记录取整后的 `resized_width / resized_height`，通过 `scale_x / scale_y` 独立还原，避免奇数尺寸缩放引起漂移。
3. **OBB 旋转框**：结果保存在 `result.obbs`（`YoloObb` 列表），包含原图坐标下的 `cx / cy / width / height / angle_rad / angle_deg`、顺次 4 角点 `corners`、外接轴对齐框 `box` 与预处理角点 `preprocessed_corners`。默认 `clip_obb_corners=False` 以保持旋转边角度准确。
4. **同类交集框合并**：开启 `merge_same_label=True` 时，仅按置信度降序将同类别且正面积相交的普通检测框合并为交集框，`raw_detections` 保留合并前结果；`segments` 始终对应原始实例，不参与合并。
5. **批量耗时口径**：`YoloTiming.preprocess_ms` 与 `inference_ms` 在批量调用时为**整批共享耗时**（`batch_size` 记录批次大小），统计吞吐时不要按结果条数重复累加。

---

## 依赖说明

- **必选基础依赖**：`numpy`、`opencv-python`
- **ONNX 推理依赖**：`onnxruntime`（CPU）或 `onnxruntime-gpu`（CUDA）；无需安装 `onnx`、`ultralytics` 或 `torch`
- **PT 推理依赖**：`ultralytics`（按需延迟导入，仅在加载 `.pt` 或显式指定 `YoloRuntime.ULTRALYTICS` 时需要）

---

## 运行测试

在 `imageTool` 根目录执行：

```bash
python3 -m unittest discover -s algo/yolo26/tests -v
```

如果环境安装了 `pytest`，也可直接运行：

```bash
pytest algo/yolo26/tests/test_yolo26.py -v
```
