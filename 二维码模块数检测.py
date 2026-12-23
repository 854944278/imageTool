"""
二维码模块数检测 —— 独立脚本，直接 print 结果，不依赖工程内其他模块。

用途：
    估出一张图里二维码的「模块像素」「模块数」「版本号」「px/module」，
    从而判断该图在当前算法下是否可读。

用法（PyCharm 直接运行，或命令行）：
    python 二维码模块数检测.py
    python 二维码模块数检测.py 图片路径 [更多图片...]
    python 二维码模块数检测.py 某个文件夹      # 批量处理该目录下的图片

依赖：numpy + opencv-python（工程已有），不需要 zxing-cpp。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# 防止 cmd/GBK 控制台下中文或符号打印报错
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

# 判定阈值（px/module）
LEVEL_GOOD = 4.0
LEVEL_MARGINAL = 3.0
LEVEL_BAD = 2.5


# ----------------------------------------------------------------------
# 读图
# ----------------------------------------------------------------------
def load_image(path: Path) -> Optional[np.ndarray]:
    """支持中文路径的读图，返回 BGR 8bit。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception as exc:
        print(f"  读取失败：{exc}")
        return None


def binarize(gray: np.ndarray) -> np.ndarray:
    """Otsu 二值化，并把深色模块变成前景(255)。"""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    return bw


# ----------------------------------------------------------------------
# 估计器 A：游程统计
# ----------------------------------------------------------------------
def module_from_runs(
    bw: np.ndarray, box: Optional[Tuple[int, int, int, int]] = None
) -> Optional[float]:
    """
    统计黑白游程长度，1 模块宽的游程出现次数最多，
    其众数即为模块宽度（像素）。
    """
    if box is not None:
        x, y, w, h = box
        region = bw[y : y + h, x : x + w]
    else:
        region = bw
    if region.size == 0:
        return None

    runs: List[int] = []
    for mat in (region, region.T):
        step = max(1, mat.shape[0] // 300)  # 最多抽样 300 行
        for line in mat[::step]:
            vals = line.astype(np.int16)
            change = np.flatnonzero(np.abs(np.diff(vals)) > 0) + 1
            edges = np.concatenate(([0], change, [vals.size]))
            lens = np.diff(edges)
            runs.extend(int(v) for v in lens.tolist() if v >= 2)

    if not runs:
        return None

    arr = np.asarray(runs, dtype=np.float32)
    ints = np.round(arr).astype(np.int32)
    hist = np.bincount(ints)
    if hist.size <= 2:
        return None

    peak = float(hist[2:].max()) if hist.size > 2 else 0.0
    if peak <= 0:
        return None

    base = None
    for length in range(2, hist.size):
        if hist[length] >= peak * 0.15:
            base = length
            break
    if base is None:
        return None

    near = arr[(arr >= base * 0.75) & (arr <= base * 1.25)]
    return float(np.median(near)) if near.size else float(base)


# ----------------------------------------------------------------------
# 估计器 B：定位图形（7:5:3 三层嵌套方框）
# ----------------------------------------------------------------------
def find_finders(bw: np.ndarray) -> List[Dict[str, float]]:
    """找出二维码的三个定位图形，返回中心/外框边长/比例。"""
    contours, hierarchy = cv2.findContours(
        bw, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return []
    hier = hierarchy[0]

    found: List[Dict[str, float]] = []
    for index, contour in enumerate(contours):
        child = hier[index][2]
        if child == -1:
            continue
        grand = hier[child][2]
        if grand == -1:
            continue

        area0 = cv2.contourArea(contour)
        area1 = cv2.contourArea(contours[child])
        area2 = cv2.contourArea(contours[grand])
        if area0 <= 0 or area1 <= 0 or area2 <= 0:
            continue

        side0 = float(np.sqrt(area0))
        if side0 < 20:
            continue
        ratio1 = float(np.sqrt(area1)) / side0
        ratio2 = float(np.sqrt(area2)) / side0
        # 期望 7:5:3 -> 0.714 / 0.428
        if not (0.55 < ratio1 < 0.85 and 0.25 < ratio2 < 0.56):
            continue

        (cx, cy), (fw, fh), angle = cv2.minAreaRect(contour)
        if fw <= 0 or fh <= 0:
            continue
        aspect = max(fw, fh) / min(fw, fh)
        if aspect > 1.4:  # 明显不是正方形，排除
            continue

        found.append(
            {
                "cx": float(cx),
                "cy": float(cy),
                "side": float((fw + fh) / 2.0),
                "angle": float(angle),
                "area": float(area0),
            }
        )

    found.sort(key=lambda item: -item["area"])
    return found[:3]


def version_from_finders(
    finders: List[Dict[str, float]], module_px: float
) -> Optional[int]:
    """用两个定位图形中心距反推总模块数（中心相距 N-7 个模块）。"""
    if len(finders) < 3 or module_px <= 0:
        return None
    best_pair = None
    best_dist = 0.0
    for i in range(len(finders)):
        for j in range(i + 1, len(finders)):
            dist = float(
                np.hypot(
                    finders[i]["cx"] - finders[j]["cx"],
                    finders[i]["cy"] - finders[j]["cy"],
                )
            )
            if dist > best_dist:
                best_dist = dist
                best_pair = (i, j)
    if best_pair is None or best_dist <= 0:
        return None
    return int(round(best_dist / module_px + 7.0))


# ----------------------------------------------------------------------
# 估计器 C：内容外框 + 版本吸附
# ----------------------------------------------------------------------
def content_bbox(bw: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """取深色内容的有效外框（排除大片空白与静区）。"""
    col_ratio = (bw > 0).mean(axis=0)
    row_ratio = (bw > 0).mean(axis=1)
    xs = np.flatnonzero(col_ratio > 0.03)
    ys = np.flatnonzero(row_ratio > 0.03)
    if xs.size == 0 or ys.size == 0:
        return None
    x0, x1 = int(xs[0]), int(xs[-1])
    y0, y1 = int(ys[0]), int(ys[-1])
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def snap_modules(estimate: float) -> Tuple[int, int]:
    """把模块数吸附到合法的 17+4V，返回 (版本, 模块数)。"""
    best_v, best_m = 1, 21
    best_err = abs(21 - estimate)
    for version in range(1, 41):
        modules = 17 + 4 * version
        err = abs(modules - estimate)
        if err < best_err:
            best_err = err
            best_v, best_m = version, modules
    return best_v, best_m


# ----------------------------------------------------------------------
# 综合判定
# ----------------------------------------------------------------------
def verdict_text(px_per_module: float) -> str:
    if px_per_module >= LEVEL_GOOD:
        return "可读（余量充足）"
    if px_per_module >= LEVEL_MARGINAL:
        return "勉强可读（建议再放大）"
    if px_per_module >= LEVEL_BAD:
        return "临界（大概率失败）"
    return "基本不可读"


def analyze(path: Path) -> None:
    print("=" * 66)
    print(f"图像：{path.name}")
    img = load_image(path)
    if img is None:
        return

    height, width = img.shape[:2]
    print(f"尺寸：{width} x {height}   通道：{img.shape[2] if img.ndim == 3 else 1}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bw = binarize(gray)

    # A：游程
    box = content_bbox(bw)
    if box is None:
        print("未找到有效深色内容，跳过。")
        return
    bx, by, bwid, bhei = box
    print(f"内容外框：{bwid} x {bhei} px  起点 ({bx}, {by})")

    m_runs = module_from_runs(bw, box)

    # B：定位图形
    finders = find_finders(bw)
    m_finder = None
    if finders:
        sides = sorted(f["side"] / 7.0 for f in finders)
        m_finder = float(np.median(sides))

    # 选择主估计值：优先定位图形，其次游程
    module_px = None
    source = ""
    if m_finder and m_runs:
        if abs(m_finder - m_runs) / max(m_finder, m_runs) < 0.25:
            module_px = (m_finder + m_runs) / 2.0
            source = "定位图形 + 游程 一致"
        else:
            module_px = m_finder
            source = "以定位图形为准（两者偏差较大）"
    elif m_finder:
        module_px = m_finder
        source = "定位图形"
    elif m_runs:
        module_px = m_runs
        source = "游程统计"

    print(
        "模块像素："
        f"定位图形={'%.2f' % m_finder if m_finder else '未检出'}  "
        f"游程={'%.2f' % m_runs if m_runs else '未检出'}"
        f"  -> 采用 {'%.2f' % module_px if module_px else '无法估计'} ({source})"
    )
    if not module_px or module_px <= 0:
        print("结论：无法估计模块大小（图像过于模糊或码区太小）")
        return

    # 模块数
    modules_from_finder = version_from_finders(finders, module_px)
    modules_from_box = int(round((bwid + bhei) / 2.0 / module_px))

    raw = modules_from_finder if modules_from_finder else modules_from_box
    version, modules = snap_modules(raw)

    print(
        f"模块数：定位图形推算={modules_from_finder if modules_from_finder else '-'}  "
        f"外框推算={modules_from_box}  -> 吸附为 {modules} x {modules}（版本 V{version}）"
    )
    print(f"定位图形数量：{len(finders)} 个"
          + (f"   旋转角约 {finders[0]['angle']:.1f} 度" if finders else ""))

    # 实际 px/module（用吸附后的尺寸反算，更贴近真实）
    px_per_module = (bwid + bhei) / 2.0 / modules
    print(f"px/module：{px_per_module:.2f}（按内容外框 {bwid}x{bhei} 反算）")
    print(f"判定：{verdict_text(px_per_module)}")

    # 参考尺寸
    need4 = (modules + 8) * 4
    need6 = (modules + 8) * 6
    print(
        f"该版本码含静区的最小尺寸参考：4 px/模块={need4} px，6 px/模块={need6} px"
    )

    # 交叉校验：用 OpenCV 自带解码器试一次（不依赖 zxing-cpp）
    try:
        detector = cv2.QRCodeDetector()
        ok, texts, points, _ = detector.detectAndDecodeMulti(img)
        if ok and texts:
            first = texts[0]
            preview = first if len(first) <= 40 else first[:40] + "..."
            print(f"OpenCV 交叉验证：解出 {len([t for t in texts if t])} 个码，内容示例：{preview}")
        else:
            print("OpenCV 交叉验证：未解出（不代表一定不可读，它的鲁棒性弱于 zxing）")
    except Exception as exc:
        print(f"OpenCV 交叉验证跳过：{exc}")

    # 置信度提示
    if modules_from_finder and abs(modules_from_finder - modules_from_box) > 4:
        print("[提示] 两种方法推算的模块数差异较大，图像可能存在透视畸变或模糊，结果仅供参考")


# ----------------------------------------------------------------------
# 入口
# ----------------------------------------------------------------------
def expand_paths(items: List[str]) -> List[Path]:
    result: List[Path] = []
    for item in items:
        path = Path(item.strip().strip('"').strip("'"))
        if path.is_dir():
            result.extend(
                sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
            )
        elif path.is_file():
            result.append(path)
        else:
            print(f"路径不存在：{path}")
    return result


def main() -> None:
    args = [a for a in sys.argv[1:] if a.strip()]
    if not args:
        try:
            text = input("输入图片路径（可直接把文件拖进控制台）：").strip()
        except EOFError:
            text = ""
        if not text:
            print("未提供图片路径。")
            return
        args = [text]

    paths = expand_paths(args)
    if not paths:
        print("没有可处理的图片。")
        return

    for path in paths:
        try:
            analyze(path)
        except Exception as exc:
            print(f"处理 {path.name} 时出错：{exc}")

    print("=" * 66)
    print(f"共处理 {len(paths)} 张图片。")


if __name__ == "__main__":
    main()
