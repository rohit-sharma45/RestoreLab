# RestoreLab

Adaptive two-phase **detect-then-restore** image restoration pipeline. Instead of running one heavy model on every photo, RestoreLab first detects the dominant degradation using a fast cascading router, then routes the image only to the matching specialist restorer.

## Pipeline Architecture

1. **Phase 1 — Cascading Router (`detectors/cascade_router.py`)**
   - **Stage 1:** Random Forest on 5 resolution-normalized handcrafted features (`lap_var`, `mean_lum`, `std_lum`, `noise_std`, `dark_frac`). Short-circuits high-confidence `Blurry` / `Noisy` predictions.
   - **Stage 2:** Frozen `facebook/dinov2-small` Layer 2 patch-token mean + std embeddings with a linear probe. Includes a 4-class override when DINOv2 strongly disagrees with Stage 1.
   - All inference, tuning, and evaluation scripts share the single `route_from_probs()` function.

2. **Phase 2 — Specialist Restoration (`restorers/runners.py`)**
   - **Clean** → Pass-through (no compute wasted, zero artifact risk)
   - **Dark** → `Zero-DCE++` + HSV vibrance boost with clipped linear contrast scaling
   - **Noisy** → `NAFNet-SIDD` (`width32`)
   - **Blurry** → `Restormer Defocus` (DPDD) with fallback to `NAFNet-GoPro` / OpenCV

3. **High-Resolution Tiling (`restorers/tiling.py`)**
   - Overlapping `512 × 512` tiles (`overlap=64`) blended with a 2D Hann window and exact integer rounding (`np.rint`).

## Setup

```bash
python -m venv venv
# Windows PowerShell
.\venv\Scripts\Activate.ps1
# Linux / Colab
source venv/bin/activate

pip install -r requirements.txt