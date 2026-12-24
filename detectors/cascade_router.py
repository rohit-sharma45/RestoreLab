from pathlib import Path
from typing import Dict, Union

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


class CascadingRouter:
    """
    Three-path cascading image degradation router:
      1. Stage 1 RF predicts Blurry/Noisy with prob >= tau_rf -> trust Stage 1 directly.
      2. Stage 1 RF predicts Clean/Dark -> Stage 2 DINOv2 binary (Clean vs Dark).
      3. Stage 1 RF predicts Blurry/Noisy with prob < tau_rf -> Stage 2 DINOv2 all 4 classes.
    """

    def __init__(
        self,
        rf_path: Path = DEFAULT_RF_PATH,
        dino_probe_path: Path = DEFAULT_DINO_PROBE_PATH,
        dino_model_name: str = DEFAULT_DINO_MODEL,
        tau_rf: float = 0.65,
        tau_dark: float = 0.50,
        device: str = None,
    ):
        self.tau_rf = float(tau_rf)
        self.tau_dark = float(tau_dark)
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
        tau_dark: float = None,
    ) -> Dict:
        """
        Accepts either a file path (str/Path) or a BGR numpy array.
        Returns a dictionary matching eval_real.py expectations.
        """
        if isinstance(img_input, (str, Path)):
            img_bgr = cv2.imread(str(img_input))
            if img_bgr is None:
                raise FileNotFoundError(f"Could not read image: {img_input}")
        else:
            img_bgr = img_input

        rf_thresh = self.tau_rf if tau_rf is None else float(tau_rf)
        dark_thresh = self.tau_dark if tau_dark is None else float(tau_dark)

        # Stage 1: Handcrafted Random Forest
        rf_feat = extract_handcrafted_5(img_bgr)
        rf_probs = self._probs_dict(
            self.rf_model.classes_,
            self.rf_model.predict_proba(rf_feat)[0],
        )
        rf_pred = max(rf_probs, key=rf_probs.get)
        rf_conf = rf_probs[rf_pred]

        # Path 1: Confident Blurry / Noisy -> short-circuit at Stage 1
        if (rf_pred == "Blurry" and rf_conf >= rf_thresh) or (rf_pred == "Noisy" and rf_conf >= 0.85):
            return {
                "final_label": rf_pred,
                "confidence": rf_conf,
                "route": "stage1",
                "routed_to_dino": False,
                "stage2_mode": None,
                "probs": rf_probs,
                "stage1_pred": rf_pred,
                "stage1_conf": rf_conf,
            }

        # Stage 2: Extract DINOv2 Layer 2 embedding
        dino_feat = self._extract_dino_layer2_mean_std(img_bgr)
        dino_probs = self._probs_dict(
            self.dino_probe.classes_,
            self.dino_probe.predict_proba(dino_feat)[0],
        )

        # Path 2: Clean / Dark -> binary DINOv2 decision
        if rf_pred in ("Clean", "Dark"):
            p_clean = dino_probs.get("Clean", 0.0)
            p_dark = dino_probs.get("Dark", 0.0)
            total = p_clean + p_dark
            if total > 0:
                p_dark_norm = p_dark / total
                p_clean_norm = p_clean / total
            else:
                p_dark_norm, p_clean_norm = 0.5, 0.5

            if p_dark_norm >= dark_thresh:
                final_label, conf = "Dark", p_dark_norm
            else:
                final_label, conf = "Clean", p_clean_norm

            return {
                "final_label": final_label,
                "confidence": conf,
                "route": "clean_vs_dark",
                "routed_to_dino": True,
                "stage2_mode": "clean_vs_dark",
                "probs": {"Clean": p_clean_norm, "Dark": p_dark_norm},
                "stage1_pred": rf_pred,
                "stage1_conf": rf_conf,
            }

        # Path 3: Uncertain Blurry / Noisy (< tau_rf) -> full 4-class DINOv2 tiebreaker
        dino_pred = max(dino_probs, key=dino_probs.get)
        dino_conf = dino_probs[dino_pred]
        return {
            "final_label": dino_pred,
            "confidence": dino_conf,
            "route": "all_4_classes",
            "routed_to_dino": True,
            "stage2_mode": "all_4_classes",
            "probs": dino_probs,
            "stage1_pred": rf_pred,
            "stage1_conf": rf_conf,
        }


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