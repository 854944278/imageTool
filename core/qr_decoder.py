"""
QR code decoding core module built on top of zxing-cpp.

Design notes
------------
* No PIL dependency: the zxing-cpp python binding accepts numpy arrays directly.
  ImageTool.spec excludes PIL, so importing it would break the frozen build.
* Variant chain: cheap variants first (raw / gray / CLAHE / inverted / upscale).
  Iteration stops as soon as one variant returns a hit, so clean images only
  pay a single decoding pass.
* Coordinate normalisation: results decoded from an upscaled variant are mapped
  back into the original image coordinate system.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import zxingcpp

    ZXING_AVAILABLE = True
    ZXING_IMPORT_ERROR: Optional[str] = None
except Exception as _exc:  # pragma: no cover - depends on environment
    zxingcpp = None  # type: ignore[assignment]
    ZXING_AVAILABLE = False
    ZXING_IMPORT_ERROR = str(_exc)


ENGINE_ZXING = "zxing-cpp"


@dataclass
class QRResult:
    """One decoded symbol."""

    text: str
    format: str = ""
    points: List[Tuple[int, int]] = field(default_factory=list)
    engine: str = ENGINE_ZXING
    elapsed_ms: float = 0.0
    mirrored: bool = False
    variant: str = ""
    roi_index: int = -1
    source_file: str = ""
    extracted: str = ""  # 由用户配置的正则从 text 中提取（如 SN）

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """Axis aligned bounding box as (x, y, w, h)."""
        if not self.points:
            return (0, 0, 0, 0)
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        x0, y0 = int(min(xs)), int(min(ys))
        return (x0, y0, int(max(xs)) - x0, int(max(ys)) - y0)


def _point_to_xy(point) -> Tuple[int, int]:
    """Convert a zxing `PointI` (or any indexable pair) to an int tuple."""
    if point is None:
        return (0, 0)
    for attr in ("x", "y"):
        if hasattr(point, attr):
            return (int(getattr(point, "x")), int(getattr(point, "y")))
    try:
        return (int(point[0]), int(point[1]))
    except Exception:
        return (0, 0)


def qr_only_formats():
    """Whitelist containing only QR Code, or None when unsupported."""
    if not ZXING_AVAILABLE:
        return None
    fmt_enum = getattr(zxingcpp, "BarcodeFormat", None)
    if fmt_enum is None:
        return None
    qr = getattr(fmt_enum, "QRCode", None)
    if qr is None:
        return None
    return [qr]


class QRDecoder:
    """zxing-cpp based decoder with a cheap-to-expensive retry chain."""

    # Below this short-side length the ROI is upscaled before another attempt.
    SMALL_SIDE_THRESHOLD = 240
    MAX_UPSCALE = 4.0

    def __init__(self) -> None:
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # Diagnostics filled by the last decode() call
        self.last_diagnostics: Dict[str, int] = {}
        self.last_variants: List[Tuple[str, np.ndarray]] = []
        self.last_elapsed_ms: float = 0.0
        self.last_error: str = ""

    # ------------------------------------------------------------------
    # Availability
    # ------------------------------------------------------------------
    @staticmethod
    def is_available() -> bool:
        return ZXING_AVAILABLE

    @staticmethod
    def available_engines() -> List[str]:
        """Engine hook. WeChatQRCode can be appended here later (P2)."""
        return [ENGINE_ZXING] if ZXING_AVAILABLE else []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def decode(
        self,
        img: Optional[np.ndarray],
        roi: Optional[Sequence[float]] = None,
        *,
        try_rotate: bool = True,
        try_downscale: bool = False,
        upscale_small: bool = True,
        formats=None,
        stop_on_first: bool = True,
    ) -> List[QRResult]:
        """
        Decode all symbols inside `roi` (x, y, w, h) of `img`.

        When `roi` is None the whole image is scanned. Returns an empty list on
        failure; call `last_diagnostics` for the per-variant hit counts.
        """
        self.last_diagnostics = {}
        self.last_variants = []
        self.last_elapsed_ms = 0.0
        self.last_error = ""

        if not ZXING_AVAILABLE:
            self.last_error = ZXING_IMPORT_ERROR or "zxing-cpp 未安装"
            return []
        if img is None or getattr(img, "size", 0) == 0:
            self.last_error = "图像为空"
            return []
        if img.ndim not in (2, 3):
            self.last_error = f"不支持的图像维度: {img.ndim}"
            return []

        t_start = time.perf_counter()

        if img.dtype != np.uint8:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

        x, y, w, h = self._clip_roi(img.shape, roi)
        sub = img[y : y + h, x : x + w]
        if sub.ndim == 3 and sub.shape[2] == 4:
            sub = cv2.cvtColor(sub, cv2.COLOR_BGRA2BGR)
        sub = np.ascontiguousarray(sub)
        if sub.size == 0:
            self.last_error = "ROI 为空"
            return []

        collected: List[QRResult] = []
        try:
            variants = self._build_variants(sub, upscale_small)
            # 诊断只保留缩略图，避免把整图的多份变体（几十 MB）常驻内存
            self.last_variants = [
                (name, self._thumbnail(var)) for name, var, _ in variants
            ]

            for name, var_img, scale in variants:
                found = self._run(var_img, try_rotate, try_downscale, formats)
                self.last_diagnostics[name] = len(found)
                if not found:
                    continue
                for raw in found:
                    res = self._to_result(raw, x, y, scale, name)
                    if res is not None:
                        collected.append(res)
                if collected and stop_on_first:
                    break
        except Exception as exc:  # 预处理/解码异常不能打断主流程
            self.last_error = f"解码异常: {exc}"

        unique: List[QRResult] = []
        seen = set()
        for res in collected:
            key = (res.text, res.bbox)
            if key in seen:
                continue
            seen.add(key)
            unique.append(res)

        self.last_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        for res in unique:
            res.elapsed_ms = self.last_elapsed_ms
        return unique

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    @staticmethod
    def _clip_roi(shape, roi: Optional[Sequence[float]]):
        height, width = shape[:2]
        if roi is None:
            return 0, 0, width, height
        try:
            x, y, w, h = [int(round(float(v))) for v in roi]
        except Exception:
            return 0, 0, width, height
        x = max(0, min(x, width - 1))
        y = max(0, min(y, height - 1))
        w = max(1, min(w, width - x))
        h = max(1, min(h, height - y))
        return x, y, w, h

    @staticmethod
    def _thumbnail(img: np.ndarray, max_side: int = 480) -> np.ndarray:
        """Small copy used for the diagnostics dialog."""
        height, width = img.shape[:2]
        longest = max(height, width)
        if longest <= max_side:
            return img
        scale = max_side / float(longest)
        return cv2.resize(
            img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )

    def _build_variants(
        self, sub: np.ndarray, upscale_small: bool
    ) -> List[Tuple[str, np.ndarray, float]]:
        variants: List[Tuple[str, np.ndarray, float]] = [("原图", sub, 1.0)]

        if sub.ndim == 3:
            gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
            variants.append(("灰度", gray, 1.0))
        else:
            gray = sub

        variants.append(("CLAHE", self._clahe.apply(gray), 1.0))
        variants.append(("反色", cv2.bitwise_not(gray), 1.0))

        h, w = gray.shape[:2]
        short_side = min(h, w)
        if upscale_small and 0 < short_side < self.SMALL_SIDE_THRESHOLD:
            scale = min(
                self.MAX_UPSCALE,
                max(2.0, self.SMALL_SIDE_THRESHOLD / float(short_side)),
            )
            big = cv2.resize(
                gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
            )
            variants.append((f"放大{scale:.1f}x", big, scale))
            variants.append((f"放大{scale:.1f}x+CLAHE", self._clahe.apply(big), scale))

        return variants

    def _run(self, img: np.ndarray, try_rotate: bool, try_downscale: bool, formats):
        kwargs = {}
        if formats is not None:
            kwargs["formats"] = formats
        if try_rotate:
            kwargs["try_rotate"] = True
        if try_downscale:
            kwargs["try_downscale"] = True
        try:
            return list(zxingcpp.read_barcodes(img, **kwargs))
        except TypeError:
            # Older bindings may not accept every keyword -> retry bare
            try:
                return list(zxingcpp.read_barcodes(img))
            except Exception:
                return []
        except Exception:
            return []

    def _to_result(
        self, raw, ox: int, oy: int, scale: float, variant: str
    ) -> Optional[QRResult]:
        text = getattr(raw, "text", "") or ""
        if not text:
            return None
        if not bool(getattr(raw, "valid", True)):
            return None

        points: List[Tuple[int, int]] = []
        position = getattr(raw, "position", None)
        if position is not None:
            for attr in ("top_left", "top_right", "bottom_right", "bottom_left"):
                pt = getattr(position, attr, None)
                if pt is None:
                    continue
                px, py = _point_to_xy(pt)
                points.append(
                    (int(round(px / scale)) + ox, int(round(py / scale)) + oy)
                )

        fmt = getattr(raw, "format", "")
        fmt_name = getattr(fmt, "name", None) or str(fmt)
        mirrored = bool(
            getattr(raw, "mirrored", False) or getattr(raw, "is_mirrored", False)
        )

        return QRResult(
            text=text,
            format=fmt_name,
            points=points,
            engine=ENGINE_ZXING,
            mirrored=mirrored,
            variant=variant,
        )

    # ------------------------------------------------------------------
    # Diagnostic helper
    # ------------------------------------------------------------------
    def diagnostics_text(self, image_shape: Optional[Tuple[int, ...]] = None) -> str:
        if self.last_error:
            return f"识别未执行：{self.last_error}"
        if not self.last_diagnostics:
            return "识别未执行"
        parts = [f"{name} {cnt}" for name, cnt in self.last_diagnostics.items()]
        shape_txt = ""
        if image_shape:
            try:
                shape_txt = f" | 图像 {image_shape[1]}×{image_shape[0]}"
            except Exception:
                shape_txt = ""
        return (
            f"变体命中：{' / '.join(parts)}\n"
            f"耗时 {self.last_elapsed_ms:.1f} ms{shape_txt}"
        )
