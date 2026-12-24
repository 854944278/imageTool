# -*- coding: utf-8 -*-
"""通用视觉算法库（algo）：即插即用、零业务耦合、零 GUI 依赖。

当前包含两个独立子包：
- ``algo.yolo26``：YOLO26 目标检测 / 实例分割 / 旋转框（OBB）推理库（原生 ONNX Runtime + 可选 Ultralytics）。
- ``algo.caliper``：1D 任意角度亚像素卡尺边缘检测算子（支持多条带分区采样与边缘对测量）。
"""

from . import caliper, yolo26

__all__ = ["caliper", "yolo26"]
