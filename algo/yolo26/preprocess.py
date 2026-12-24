# -*- coding: utf-8 -*-
"""YOLO26 图像预处理模块：仅负责内存图像的缩放、补边与通道整理，不读文件、不还原坐标。"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from .types import ImageTransform, PreprocessConfig, PreprocessMode


def prepare_image(
    image: np.ndarray,
    config: Optional[PreprocessConfig] = None,
) -> Tuple[np.ndarray, ImageTransform]:
    """整理内存图像用于模型输入，返回 ``(processed_image, ImageTransform)``。

    约定：
    - ``image`` 必须是非空 ``uint8`` 二维灰度图或三通道 BGR NumPy 数组，不接受图片路径。
    - 灰度图自动复制为 BGR 三通道；始终返回独立副本，绝不修改调用方原始图像。
    - ``RESIZE_PADDING`` 按目标画布等比例缩放长边并居中补边，支持方图或 ``(width, height)``。
    - ``PADDING`` 不缩放，仅居中补边；原图任一边大于目标画布时抛出 ``ValueError``。
    - ``NONE`` 跳过缩放与补边，仅执行合法性校验、灰度转三通道与可选通道转换。
    """
    if config is None:
        config = PreprocessConfig()
    if not isinstance(config, PreprocessConfig):
        raise TypeError("config must be PreprocessConfig.")
    if (
        not isinstance(image, np.ndarray)
        or image.size == 0
        or image.dtype != np.uint8
        or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3))
    ):
        raise ValueError("image must be a non-empty uint8 grayscale or BGR numpy array.")

    height, width = image.shape[:2]
    source = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()

    left = top = right = bottom = 0
    resized_width, resized_height = width, height

    if config.mode is not PreprocessMode.NONE:
        target_w = config.target_width
        target_h = config.target_height
        if config.mode is PreprocessMode.PADDING:
            if width > target_w or height > target_h:
                raise ValueError(
                    f"padding mode cannot shrink image ({width}x{height}) "
                    f"larger than target canvas ({target_w}x{target_h})."
                )
        else:
            scale = min(target_w / float(width), target_h / float(height))
            resized_width = min(target_w, max(1, int(round(width * scale))))
            resized_height = min(target_h, max(1, int(round(height * scale))))
            interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            if resized_width != width or resized_height != height:
                source = cv2.resize(source, (resized_width, resized_height), interpolation=interpolation)

        pad_width = target_w - resized_width
        pad_height = target_h - resized_height
        left = pad_width // 2
        right = pad_width - left
        top = pad_height // 2
        bottom = pad_height - top
        if left > 0 or right > 0 or top > 0 or bottom > 0:
            source = cv2.copyMakeBorder(
                source,
                top,
                bottom,
                left,
                right,
                cv2.BORDER_CONSTANT,
                value=config.padding_color,
            )

    # 补边色按 BGR 定义，先补边再统一换色，确保图像区域与补边区域通道一致。
    if config.convert_bgr_to_rgb:
        source = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)

    transform = ImageTransform(
        original_width=width,
        original_height=height,
        resized_width=resized_width,
        resized_height=resized_height,
        pad_left=left,
        pad_top=top,
        pad_right=right,
        pad_bottom=bottom,
    )
    return source, transform
