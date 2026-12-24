# `algo` 通用视觉算法库

`algo` 是可整包复制到其他 Python 视觉工程中长期复用的即插即用算法库，不包含项目模型路径、配方参数、OK/NG 判定或任何 GUI（PyQt）依赖。

## 目录结构

```text
algo/
├── __init__.py
├── README.md
├── yolo26/                   # YOLO26 推理库（Detect / Segment / OBB，原生 ONNX Runtime + 可选 Ultralytics）
│   ├── __init__.py
│   ├── types.py
│   ├── preprocess.py
│   ├── postprocess.py
│   ├── onnx_backend.py
│   ├── model.py
│   ├── README.md
│   ├── examples/
│   └── tests/
└── caliper/                  # 1D 任意角度亚像素卡尺算子（支持多条带分区采样、单边/边缘对）
    ├── __init__.py
    ├── types.py
    ├── edge.py
    ├── README.md
    └── tests/
```

## 快速导入

```python
# YOLO26 推理
from algo.yolo26 import YoloTask, YoloModelConfig, YoloInferenceConfig, load_model, warmup_model, infer

# 1D 卡尺测量
from algo.caliper import CaliperMode, CaliperPolarity, CaliperParams, detect_caliper_edges
```

## 运行算法库全部测试

```bash
python3 -m unittest discover -s algo/yolo26/tests -v
python3 -m unittest discover -s algo/caliper/tests -v
```
