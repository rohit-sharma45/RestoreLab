import cv2
import numpy as np


def extract_features(image_bgr: np.ndarray) -> dict:
    """Extract physical degradation features from a uint8 BGR image."""
    # 1. Convert color image (H, W, 3) to grayscale (H, W) in float32
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 2. BLUR: Variance of the Laplacian (sharp edges = high variance)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    blur_score = float(laplacian.var())

    # 3. NOISE: Estimate grain via high-pass difference (MAD estimator)
    smoothed = cv2.GaussianBlur(gray, (3, 3), 0)
    residual = gray - smoothed
    noise_estimate = float(np.median(np.abs(residual)) / 0.6745)

    # 4. LOW-LIGHT: Average brightness & fraction of very dark pixels (< 40)
    mean_luminance = float(gray.mean())
    dark_ratio = float(np.mean(gray < 40.0))

    # 5. JPEG BLOCKINESS: Average jump across 8x8 block borders vs inside blocks
    vert_diffs = np.abs(gray[:, 1:] - gray[:, :-1])
    boundary_mean = float(vert_diffs[:, 7::8].mean())
    interior_mask = np.ones(vert_diffs.shape[1], dtype=bool)
    interior_mask[7::8] = False
    interior_mean = float(vert_diffs[:, interior_mask].mean())
    blockiness = boundary_mean / (interior_mean + 1e-6)

    return {
        "blur_laplacian_var": blur_score,
        "noise_mad": noise_estimate,
        "mean_luminance": mean_luminance,
        "dark_ratio": dark_ratio,
        "jpeg_blockiness": blockiness,
    }


if __name__ == "__main__":
    # Create a clean test image with sharp white/black stripes (high edge contrast)
    clean = np.zeros((256, 256, 3), dtype=np.uint8)
    clean[:, ::16] = 255  # Crisp vertical white lines every 16 pixels

    # Create 3 damaged versions
    noisy = np.clip(clean.astype(np.float32) + np.random.normal(0, 25, clean.shape), 0, 255).astype(np.uint8)
    blurry = cv2.GaussianBlur(clean, (15, 15), 5)
    dark = (clean.astype(np.float32) * 0.25).astype(np.uint8)

    for name, img in [("Clean", clean), ("Noisy", noisy), ("Blurry", blurry), ("Dark", dark)]:
        feats = extract_features(img)
        print(
            f"{name:6s} | "
            f"Blur: {feats['blur_laplacian_var']:7.1f} | "
            f"Noise: {feats['noise_mad']:5.2f} | "
            f"Lum: {feats['mean_luminance']:5.1f} | "
            f"DarkRatio: {feats['dark_ratio']:.2f} | "
            f"Blockiness: {feats['jpeg_blockiness']:.2f}"
        )