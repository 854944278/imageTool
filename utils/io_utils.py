"""
Image I/O and conversion utilities for OpenCV and PyQt6.
Supports unicode/UTF-8 paths and safe memory management.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np
from PyQt6.QtGui import QImage, QPixmap


def read_image(file_path: str) -> Optional[np.ndarray]:
    """
    Read an image from disk safely, supporting Unicode/non-ASCII file paths.
    Returns BGR or Grayscale uint8 numpy array, or None if failed.
    """
    try:
        path = Path(file_path)
        if not path.is_file():
            return None
        
        # Read file as bytes to avoid OpenCV Unicode path issues on Windows/Linux
        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        
        # Normalize channels: handle BGRA -> BGR or 16-bit to 8-bit if necessary
        if img.dtype != np.uint8:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

        if len(img.shape) == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            
        return img
    except Exception as e:
        print(f"Error reading image {file_path}: {e}")
        return None


def save_image(file_path: str, img: np.ndarray) -> bool:
    """
    Save an image to disk safely, supporting Unicode/non-ASCII file paths.
    """
    try:
        ext = Path(file_path).suffix
        if not ext:
            ext = ".png"
            file_path += ext
        
        success, encoded = cv2.imencode(ext, img)
        if not success:
            return False
        
        encoded.tofile(file_path)
        return True
    except Exception as e:
        print(f"Error saving image to {file_path}: {e}")
        return False


def cv_to_qimage(img: np.ndarray) -> QImage:
    """
    Convert a numpy OpenCV image (BGR or Grayscale uint8) to a QImage.
    Always uses .copy() to decouple QImage memory buffer from numpy.
    """
    if img is None or img.size == 0:
        return QImage()
    
    img = np.ascontiguousarray(img)
    
    if len(img.shape) == 2:  # Grayscale
        height, width = img.shape
        bytes_per_line = width
        qimg = QImage(
            img.data,
            width,
            height,
            bytes_per_line,
            QImage.Format.Format_Grayscale8,
        )
        return qimg.copy()
    elif len(img.shape) == 3:  # BGR
        height, width, channels = img.shape
        if channels == 3:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            rgb = np.ascontiguousarray(rgb)
            bytes_per_line = width * 3
            qimg = QImage(
                rgb.data,
                width,
                height,
                bytes_per_line,
                QImage.Format.Format_RGB888,
            )
            return qimg.copy()
        elif channels == 4:
            rgba = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
            rgba = np.ascontiguousarray(rgba)
            bytes_per_line = width * 4
            qimg = QImage(
                rgba.data,
                width,
                height,
                bytes_per_line,
                QImage.Format.Format_RGBA8888,
            )
            return qimg.copy()
            
    return QImage()


def cv_to_qpixmap(img: np.ndarray) -> QPixmap:
    """Convert OpenCV image to QPixmap."""
    qimg = cv_to_qimage(img)
    return QPixmap.fromImage(qimg)


def get_pixel_info(img: np.ndarray, x: int, y: int) -> Optional[Dict[str, Any]]:
    """
    Extract pixel coordinates, gray intensity, and RGB/BGR values at (x, y).
    Returns None if (x, y) is out of bounds.
    """
    if img is None or img.size == 0:
        return None
    
    h, w = img.shape[:2]
    if x < 0 or x >= w or y < 0 or y >= h:
        return None
    
    is_gray = (len(img.shape) == 2)
    if is_gray:
        val = int(img[y, x])
        gray = val
        r = g = b = val
    else:
        b = int(img[y, x, 0])
        g = int(img[y, x, 1])
        r = int(img[y, x, 2])
        gray = int(round(0.299 * r + 0.587 * g + 0.114 * b))
        gray = max(0, min(255, gray))
    
    hex_color = f"#{r:02X}{g:02X}{b:02X}"
    
    return {
        "x": x,
        "y": y,
        "width": w,
        "height": h,
        "gray": gray,
        "r": r,
        "g": g,
        "b": b,
        "rgb": (r, g, b),
        "bgr": (b, g, r),
        "hex": hex_color,
        "is_gray": is_gray
    }
