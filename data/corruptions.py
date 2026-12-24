import cv2
import numpy as np


def add_noise(image_bgr: np.ndarray, severity: str = "moderate") -> np.ndarray:
    """Add grainy speckles to a photo."""
    levels = {"mild": 10.0, "moderate": 25.0, "severe": 45.0}
    sigma = levels[severity]
    noise = np.random.normal(0, sigma, image_bgr.shape)
    noisy = image_bgr.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_blur(image_bgr: np.ndarray, severity: str = "moderate") -> np.ndarray:
    """Smear the photo to simulate shaky hands (motion blur)."""
    sizes = {"mild": 5, "moderate": 11, "severe": 19}
    k = sizes[severity]
    # Make a flat horizontal line filter (like the camera moving sideways)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(image_bgr, -1, kernel)


def add_low_light(image_bgr: np.ndarray, severity: str = "moderate") -> np.ndarray:
    """Dim the photo to simulate poor lighting."""
    factors = {"mild": 0.6, "moderate": 0.35, "severe": 0.18}
    dimmed = image_bgr.astype(np.float32) * factors[severity]
    return np.clip(dimmed, 0, 255).astype(np.uint8)