# 1D 卡尺算子库 (`algo.caliper`)

独立于 GUI 的任意角度 1D 亚像素卡尺边缘检测算子，仅依赖 `numpy` 与 `opencv-python`，可直接复制到其他视觉工程复用。

## 核心特性

- **任意角度线段 + 可调投影宽度**：一次性向量化 `cv2.remap` 双线性条带采样（自动剔除越界行），算法层不限制 `width` 上限。
- **多条带分区采样 (`sample_count`)**：将投影宽度 `width` 沿法向均分为 `N` 个不重叠子条带独立找边，支持倾斜边、弧边及局部反光/缺口检测，并统计命中率 `found_sample_count / sample_count`。
- **高精度定位**：平顶居中 + 异号邻点隔离抛物线亚像素；阈值与最强边采用原始剖面跨度差 `s[i+k] - s[i-k]`，不受平滑压低。
- **单边与边缘对测量**：支持亮带/暗带、宽范围约束、最大中心偏移、3 种优选策略（最强对比度 / 最接近中心 / 最接近目标宽度）以及允许跨杂边配对。
- **强类型枚举 + 字符串兼容**：`CaliperMode`、`CaliperPolarity`、`PairBandType`、`PairScoreMode` 继承 `(str, Enum)`，同时支持 `to_dict()` JSON 序列化。

## 使用示例

```python
import cv2
from algo.caliper import (
    CaliperMode,
    CaliperParams,
    CaliperPolarity,
    detect_caliper_edges,
)

img = cv2.imread("part.png", cv2.IMREAD_GRAYSCALE)
params = CaliperParams(
    mode=CaliperMode.STRONGEST,
    polarity=CaliperPolarity.DARK_TO_BRIGHT,
    threshold=20.0,
    smooth=3,
    width=40,
    span=1,
    sample_count=5,  # 将 40px 带宽均分为 5 个子条带各自找边
)
result = detect_caliper_edges(img, (20, 100), (200, 100), params)
print(f"命中分区: {result.found_sample_count}/{result.sample_count}")
for strip in result.strips:
    if strip.found:
        e = strip.selected[0]
        print(f"区{strip.strip_index + 1}: ({e.x:.2f}, {e.y:.2f}), contrast={e.contrast:.1f}")
```
