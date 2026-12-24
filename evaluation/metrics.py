import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def compute_metrics(clean_img: np.ndarray, restored_img: np.ndarray) -> dict:
    """
    Expects RGB uint8 images of shape (H, W, 3) in range [0, 255].
    Returns PSNR (dB) and SSIM.
    """
    psnr = peak_signal_noise_ratio(clean_img, restored_img, data_range=255)
    ssim = structural_similarity(
        clean_img, restored_img, data_range=255, channel_axis=-1
    )
    return {"psnr": round(float(psnr), 3), "ssim": round(float(ssim), 4)}