from typing import Callable
import numpy as np


def _make_blend_window(h: int, w: int) -> np.ndarray:
    """2D Hann window so overlapping tiles blend smoothly without seam artifacts."""
    wy = np.hanning(h) if h > 1 else np.ones(1, dtype=np.float32)
    wx = np.hanning(w) if w > 1 else np.ones(1, dtype=np.float32)
    win = np.outer(wy, wx).astype(np.float32)
    return np.clip(win, 1e-4, 1.0)[..., None]


def process_tiled(
    img_bgr: np.ndarray,
    fn: Callable[[np.ndarray], np.ndarray],
    tile_size: int = 512,
    overlap: int = 64,
) -> np.ndarray:
    """
    Runs an image restoration function `fn(tile_bgr) -> tile_bgr` using overlapping
    tiles with feathered blending. If the image is smaller than `tile_size`, runs
    `fn` directly in one pass.
    """
    if not (0 <= overlap < tile_size):
        raise ValueError(f"Invalid overlap ({overlap}): must satisfy 0 <= overlap < tile_size ({tile_size}).")

    h, w = img_bgr.shape[:2]
    if h <= tile_size and w <= tile_size:
        return fn(img_bgr)

    stride = tile_size - overlap

    acc = np.zeros((h, w, 3), dtype=np.float32)
    weight = np.zeros((h, w, 1), dtype=np.float32)

    y_starts = list(range(0, max(h - tile_size, 0) + 1, stride))
    x_starts = list(range(0, max(w - tile_size, 0) + 1, stride))
    if y_starts[-1] != max(h - tile_size, 0):
        y_starts.append(max(h - tile_size, 0))
    if x_starts[-1] != max(w - tile_size, 0):
        x_starts.append(max(w - tile_size, 0))

    for y0 in y_starts:
        for x0 in x_starts:
            y1 = min(y0 + tile_size, h)
            x1 = min(x0 + tile_size, w)
            tile = img_bgr[y0:y1, x0:x1]
            restored_tile = fn(tile).astype(np.float32)

            win = _make_blend_window(y1 - y0, x1 - x0)
            acc[y0:y1, x0:x1] += restored_tile * win
            weight[y0:y1, x0:x1] += win

    out = acc / np.maximum(weight, 1e-6)
    return np.rint(np.clip(out, 0, 255)).astype(np.uint8)