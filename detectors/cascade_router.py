from pathlib import Path
from typing import Dict, Optional, Union

import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

CLASSES = ["Blurry", "Clean", "Dark", "Noisy"]
CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
DEFAULT_RF_PATH = CHECKPOINT_DIR / "rf_v2_large.joblib"
DEFAULT_DINO_PROBE_PATH = CHECKPOINT_DIR / "dinov2_layer2_v2_large.joblib"
DEFAULT_DINO_MODEL = "facebook/dinov2-small"


def extract_handcrafted_5(img_bgr: np.ndarray, max_side: int = 512) -> np.ndarray:
    """
    Resolution-normalized 5 handcrafted features matching the Colab v2 training script:
    [lap_var, mean_lum, std_lum, noise_std, dark_frac].
    """
    h, w = img_bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale != 1.0:
        img_bgr = cv2.resize(
            img_bgr,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    mean_lum = float(gray.mean())
    std_lum = float(gray.std())
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    noise_std = float(np.std(gray - blur))
    dark_frac = float(np.mean(gray < 40.0))

    return np.array([[lap_var, mean_lum, std_lum, noise_std, dark_frac]], dtype=np.float32)


def route_from_probs(
    rf_probs: Dict[str, float],
    dino_probs: Optional[Dict[str, float]],
    tau_rf: float = 0.65,
    tau_rf_noisy: float = 0.85,
    tau_dark: float = 0.50,
    tau_override: float = 0.50,
) -> Dict:
    """
    Single shared routing function used by inference, tuning, and evaluation.

    Paths:
    1. stage1        : RF predicts Blurry (>= tau_rf) or Noisy (>= tau_rf_noisy) -> trust Stage 1 directly.
    2. all_4_classes : RF is uncertain on Blurry/Noisy, OR DINOv2 strongly disagrees with RF Clean/Dark
                       (puts >= tau_override probability on Blurry or Noisy) -> full 4-class DINOv2 decision.
    3. clean_vs_dark : RF predicts Clean/Dark and DINOv2 agrees it is not Blurry/Noisy -> binary Clean vs Dark.
    """
    rf_pred = max(rf_probs, key=rf_probs.get)
    rf_conf = float(rf_probs[rf_pred])

    # Path 1: Confident Blurry / Noisy -> short-circuit at Stage 1
    if (rf_pred == "Blurry" and rf_conf >= tau_rf) or (rf_pred == "Noisy" and rf_conf >= tau_rf_noisy):
        return {
            "final_label": rf_pred,
            "confidence": rf_conf,
            "route": "stage1",
            "routed_to_dino": False,
            "stage2_mode": None,
            "probs": rf_probs,
            "stage1_pred": rf_pred,
            "stage1_conf": rf_conf,
            "stage1_rf_probs": rf_probs,
        }

    if dino_probs is None:
        raise ValueError("dino_probs is required whenever Stage 1 does not short-circuit.")

    # Check if DINOv2 strongly disagrees with a Clean/Dark RF prediction (Bug 4 fix)
    if rf_pred in ("Clean", "Dark"):
        other_max = max(dino_probs.get("Blurry", 0.0), dino_probs.get("Noisy", 0.0))
        if other_max >= tau_override:
            dino_pred = max(dino_probs, key=dino_probs.get)
            return {
                "final_label": dino_pred,
                "confidence": float(dino_probs[dino_pred]),
                "route": "all_4_classes",
                "routed_to_dino": True,
                "stage2_mode": "all_4_classes",
                "probs": dino_probs,
                "stage1_pred": rf_pred,
                "stage1_conf": rf_conf,
                "stage1_rf_probs": rf_probs,
                "stage2_dino_all_probs": dino_probs,
            }

        # Path 2: Clean / Dark -> binary DINOv2 decision
        p_clean = float(dino_probs.get("Clean", 0.0))
        p_dark = float(dino_probs.get("Dark", 0.0))
        total = p_clean + p_dark
        if total > 0:
            p_dark_norm = p_dark / total
            p_clean_norm = p_clean / total
        else:
            p_dark_norm, p_clean_norm = 0.5, 0.5

        if p_dark_norm >= tau_dark:
            final_label, conf = "Dark", p_dark_norm
        else:
            final_label, conf = "Clean", p_clean_norm

        cd_probs = {"Clean": p_clean_norm, "Dark": p_dark_norm}
        return {
            "final_label": final_label,
            "confidence": float(conf),
            "route": "clean_vs_dark",
            "routed_to_dino": True,
            "stage2_mode": "clean_vs_dark",
            "probs": cd_probs,
            "stage1_pred": rf_pred,
            "stage1_conf": rf_conf,
            "stage1_rf_probs": rf_probs,
            "stage2_dino_cd_probs": cd_probs,
            "stage2_dino_all_probs": dino_probs,
        }

    # Path 3: Uncertain Blurry / Noisy -> full 4-class DINOv2 tiebreaker
    dino_pred = max(dino_probs, key=dino_probs.get)
    return {
        "final_label": dino_pred,
        "confidence": float(dino_probs[dino_pred]),
        "route": "all_4_classes",
        "routed_to_dino": True,
        "stage2_mode": "all_4_classes",
        "probs": dino_probs,
        "stage1_pred": rf_pred,
        "stage1_conf": rf_conf,
        "stage1_rf_probs": rf_probs,
        "stage2_dino_all_probs": dino_probs,
    }


class CascadingRouter:
    """Three-path cascading image degradation router using the shared route_from_probs()."""

    def __init__(
        self,
        rf_path: Path = DEFAULT_RF_PATH,
        dino_probe_path: Path = DEFAULT_DINO_PROBE_PATH,
        dino_model_name: str = DEFAULT_DINO_MODEL,
        tau_rf: float = 0.65,
        tau_rf_noisy: float = 0.85,
        tau_dark: float = 0.50,
        tau_override: float = 0.50,
        device: str = None,
    ):
        self.tau_rf = float(tau_rf)
        self.tau_rf_noisy = float(tau_rf_noisy)
        self.tau_dark = float(tau_dark)
        self.tau_override = float(tau_override)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if not Path(rf_path).exists():
            raise FileNotFoundError(f"Stage 1 RF checkpoint not found: {rf_path}")
        if not Path(dino_probe_path).exists():
            raise FileNotFoundError(f"Stage 2 DINOv2 probe checkpoint not found: {dino_probe_path}")

        self.rf_model = joblib.load(rf_path)
        self.dino_probe = joblib.load(dino_probe_path)

        self.processor = AutoImageProcessor.from_pretrained(dino_model_name)
        self.dino_model = AutoModel.from_pretrained(dino_model_name).to(self.device)
        self.dino_model.eval()

    def _extract_dino_layer2_mean_std(self, img_bgr: np.ndarray) -> np.ndarray:
        """Extract Layer 2 patch-token mean + std embedding matching Colab v2 training."""
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)

        with torch.no_grad():
            inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)
            outputs = self.dino_model(**inputs, output_hidden_states=True)
            tokens = outputs.hidden_states[2][:, 1:, :]  # skip CLS token
            feat = torch.cat([tokens.mean(dim=1), tokens.std(dim=1)], dim=-1)
            return feat.cpu().numpy()

    def _probs_dict(self, classes, probs_row) -> Dict[str, float]:
        return {str(k): float(v) for k, v in zip(classes, probs_row)}

    def predict(
        self,
        img_input: Union[str, Path, np.ndarray],
        tau_rf: float = None,
        tau_rf_noisy: float = None,
        tau_dark: float = None,
        tau_override: float = None,
    ) -> Dict:
        if isinstance(img_input, (str, Path)):
            img_bgr = cv2.imread(str(img_input))
            if img_bgr is None:
                raise FileNotFoundError(f"Could not read image: {img_input}")
        else:
            img_bgr = img_input

        rf_t = self.tau_rf if tau_rf is None else float(tau_rf)
        rf_n_t = self.tau_rf_noisy if tau_rf_noisy is None else float(tau_rf_noisy)
        dark_t = self.tau_dark if tau_dark is None else float(tau_dark)
        ovr_t = self.tau_override if tau_override is None else float(tau_override)

        # Stage 1: Handcrafted Random Forest
        rf_feat = extract_handcrafted_5(img_bgr)
        rf_probs = self._probs_dict(
            self.rf_model.classes_,
            self.rf_model.predict_proba(rf_feat)[0],
        )
        rf_pred = max(rf_probs, key=rf_probs.get)
        rf_conf = rf_probs[rf_pred]

        # Skip DINOv2 forward pass when Stage 1 short-circuits
        if (rf_pred == "Blurry" and rf_conf >= rf_t) or (rf_pred == "Noisy" and rf_conf >= rf_n_t):
            return route_from_probs(
                rf_probs, None,
                tau_rf=rf_t, tau_rf_noisy=rf_n_t,
                tau_dark=dark_t, tau_override=ovr_t,
            )

        # Stage 2: Extract DINOv2 Layer 2 embedding
        dino_feat = self._extract_dino_layer2_mean_std(img_bgr)
        dino_probs = self._probs_dict(
            self.dino_probe.classes_,
            self.dino_probe.predict_proba(dino_feat)[0],
        )
        return route_from_probs(
            rf_probs, dino_probs,
            tau_rf=rf_t, tau_rf_noisy=rf_n_t,
            tau_dark=dark_t, tau_override=ovr_t,
        )


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python detectors/cascade_router.py <path_to_image>")
        sys.exit(0)

    img_path = Path(sys.argv[1])
    router = CascadingRouter()
    res = router.predict(img_path)
    print(f"Image : {img_path.name}")
    print(f"Pred  : {res['final_label']} (conf={res['confidence']:.3f}, via {res['route']})")
    print(f"Probs : {res['probs']}")