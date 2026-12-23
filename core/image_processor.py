"""
Image Processing Core Module using OpenCV.
Provides fundamental image processing operations for the Qt GUI tool.
"""

from typing import Tuple, Optional
import cv2
import numpy as np


class ImageProcessor:
    """Core image processing operations using OpenCV."""

    @staticmethod
    def ensure_grayscale(img: np.ndarray) -> np.ndarray:
        """Ensure the image is single-channel grayscale."""
        if img is None:
            return None
        if len(img.shape) == 2:
            return img.copy()
        elif len(img.shape) == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img.copy()

    @staticmethod
    def to_grayscale(img: np.ndarray) -> np.ndarray:
        """Convert BGR image to grayscale (single channel)."""
        if img is None:
            return None
        if len(img.shape) == 2:
            return img.copy()
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def adjust_brightness_contrast(
        img: np.ndarray, brightness: int = 0, contrast: int = 0
    ) -> np.ndarray:
        """
        Adjust brightness and contrast.
        brightness: [-100, 100]
        contrast: [-100, 100]
        """
        if img is None:
            return None

        # Convert contrast [-100, 100] to alpha [0.0, 3.0], where 0 maps to 1.0
        if contrast > 0:
            alpha = 1.0 + (contrast / 100.0) * 2.0  # up to 3.0
        else:
            alpha = 1.0 + (contrast / 100.0) * 0.9  # down to 0.1

        # Beta is directly the brightness offset [-100, 100]
        beta = float(brightness)

        return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    @staticmethod
    def invert_colors(img: np.ndarray) -> np.ndarray:
        """Invert pixel intensities (255 - value)."""
        if img is None:
            return None
        return cv2.bitwise_not(img)

    @staticmethod
    def threshold_binary(
        img: np.ndarray, thresh_val: int = 127, inverted: bool = False
    ) -> np.ndarray:
        """Apply binary thresholding on grayscale image."""
        if img is None:
            return None
        gray = ImageProcessor.ensure_grayscale(img)
        mode = cv2.THRESH_BINARY_INV if inverted else cv2.THRESH_BINARY
        _, result = cv2.threshold(gray, thresh_val, 255, mode)
        return result

    @staticmethod
    def threshold_otsu(
        img: np.ndarray, inverted: bool = False
    ) -> Tuple[np.ndarray, float]:
        """
        Apply Otsu's automatic thresholding.
        Returns: (result_image, computed_threshold_value)
        """
        if img is None:
            return None, 0.0
        gray = ImageProcessor.ensure_grayscale(img)
        mode = (cv2.THRESH_BINARY_INV if inverted else cv2.THRESH_BINARY) | cv2.THRESH_OTSU
        computed_thresh, result = cv2.threshold(gray, 0, 255, mode)
        return result, computed_thresh

    @staticmethod
    def gaussian_blur(
        img: np.ndarray, ksize: int = 5, sigma: float = 0.0
    ) -> np.ndarray:
        """Apply Gaussian blur. ksize must be an odd positive integer."""
        if img is None:
            return None
        # Ensure ksize is odd and >= 1
        ksize = max(1, ksize)
        if ksize % 2 == 0:
            ksize += 1
        return cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)

    @staticmethod
    def mean_blur(img: np.ndarray, ksize: int = 5) -> np.ndarray:
        """Apply mean (box) filter. ksize must be >= 1."""
        if img is None:
            return None
        ksize = max(1, ksize)
        return cv2.blur(img, (ksize, ksize))

    @staticmethod
    def median_blur(img: np.ndarray, ksize: int = 5) -> np.ndarray:
        """Apply median blur. ksize must be an odd integer >= 3."""
        if img is None:
            return None
        ksize = max(3, ksize)
        if ksize % 2 == 0:
            ksize += 1
        return cv2.medianBlur(img, ksize)

    @staticmethod
    def canny_edge(
        img: np.ndarray, threshold1: int = 50, threshold2: int = 150
    ) -> np.ndarray:
        """
        Apply Canny edge detector.
        threshold1: Lower hysteresis threshold
        threshold2: Upper hysteresis threshold
        """
        if img is None:
            return None
        gray = ImageProcessor.ensure_grayscale(img)
        return cv2.Canny(gray, threshold1, threshold2)

    @staticmethod
    def sobel_edge(
        img: np.ndarray, ksize: int = 3, mode: str = "both"
    ) -> np.ndarray:
        """
        Apply Sobel edge detection.
        mode: 'x', 'y', or 'both'
        ksize: 1, 3, 5, or 7
        """
        if img is None:
            return None
        gray = ImageProcessor.ensure_grayscale(img)
        ksize = max(1, min(7, ksize))
        if ksize % 2 == 0:
            ksize += 1

        if mode == "x":
            grad = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
            abs_grad = cv2.convertScaleAbs(grad)
            return abs_grad
        elif mode == "y":
            grad = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
            abs_grad = cv2.convertScaleAbs(grad)
            return abs_grad
        else:  # 'both'
            grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
            abs_x = cv2.convertScaleAbs(grad_x)
            abs_y = cv2.convertScaleAbs(grad_y)
            return cv2.addWeighted(abs_x, 0.5, abs_y, 0.5, 0)

    @staticmethod
    def morphology_operation(
        img: np.ndarray,
        op_type: str = "dilate",
        ksize: int = 3,
        iterations: int = 1,
        shape: int = cv2.MORPH_RECT,
    ) -> np.ndarray:
        """
        Perform morphological operation (dilate or erode).
        op_type: 'dilate' or 'erode'
        ksize: kernel size (odd integer >= 1)
        iterations: number of times to apply
        """
        if img is None:
            return None
        ksize = max(1, ksize)
        if ksize % 2 == 0:
            ksize += 1
        iterations = max(1, iterations)

        kernel = cv2.getStructuringElement(shape, (ksize, ksize))
        if op_type.lower() == "erode":
            return cv2.erode(img, kernel, iterations=iterations)
        else:
            return cv2.dilate(img, kernel, iterations=iterations)
