import time
from pathlib import Path
import cv2
import numpy as np
from skimage import data as skdata

from data.corruptions import add_noise
from evaluation.metrics import compute_metrics

# 1. Load a clean 256x256 crop from scikit-image's built-in cat photo
clean = skdata.chelsea()[:256, :256]  # RGB uint8

# 2. Apply Moderate sensor noise
noisy = add_noise(clean, severity="moderate")
bad_scores = compute_metrics(clean, noisy)
print(f"Degraded (Noisy)  -> PSNR: {bad_scores['psnr']} dB | SSIM: {bad_scores['ssim']}")

# 3. Quick classical baseline sanity check (Non-Local Means) + timing
t0 = time.perf_counter()
denoised = cv2.fastNlMeansDenoisingColored(
    noisy, None, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21
)
elapsed = time.perf_counter() - t0

good_scores = compute_metrics(clean, denoised)
print(f"Classical NLM     -> PSNR: {good_scores['psnr']} dB | SSIM: {good_scores['ssim']} | Time: {elapsed:.3f}s")

# 4. Save side-by-side image to inspect visually
Path("results").mkdir(parents=True, exist_ok=True)
side_by_side = np.hstack([clean, noisy, denoised])
out_path = Path("results/sanity_check_preview.png")
cv2.imwrite(str(out_path), cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR))
print(f"Saved visual check to {out_path}")