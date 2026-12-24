from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from cascade_router import CascadingRouter, extract_handcrafted_5

# Adjust if your DIV2K_valid_HR folder is stored elsewhere
ROOT = Path(__file__).resolve().parent.parent
VALID_DIR = ROOT / "data" / "raw" / "DIV2K" / "DIV2K_valid_HR"
SEVERITIES = [1, 2, 3]


def add_noise(img: np.ndarray, severity: int = 2) -> np.ndarray:
    sigma = {1: 15, 2: 25, 3: 40}[severity]
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_blur(img: np.ndarray, severity: int = 2) -> np.ndarray:
    k = {1: 5, 2: 9, 3: 15}[severity]
    return cv2.GaussianBlur(img, (k, k), 0)


def add_low_light(img: np.ndarray, severity: int = 2) -> np.ndarray:
    factor = {1: 0.45, 2: 0.30, 3: 0.18}[severity]
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def predict_from_array(router: CascadingRouter, img_bgr: np.ndarray) -> tuple[str, bool]:
    """Run CascadingRouter directly on an in-memory BGR image."""
    # Stage 1: Fast Handcrafted Random Forest
    h_feat = extract_handcrafted_5(img_bgr)
    rf_pred = router.rf_model.predict(h_feat)[0]

    if rf_pred in {"Blurry", "Noisy"}:
        return rf_pred, False

    # Stage 2: DINOv2 Layer 2 (Clean vs Dark only)
    dino_feat = router._extract_dino_layer2_mean_std(img_bgr)
    all_probs = dict(
        zip(router.dino_probe.classes_, router.dino_probe.predict_proba(dino_feat)[0])
    )
    p_clean = float(all_probs.get("Clean", 0.0))
    p_dark = float(all_probs.get("Dark", 0.0))
    return ("Dark" if p_dark >= p_clean else "Clean"), True


def main():
    if not VALID_DIR.exists():
        raise FileNotFoundError(
            f"DIV2K_valid_HR not found at {VALID_DIR}. Update VALID_DIR at the top of this script."
        )

    np.random.seed(42)
    image_paths = sorted(
        [p for p in VALID_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )
    print(f"Found {len(image_paths)} source images in {VALID_DIR}")

    router = CascadingRouter()

    y_true, y_pred = [], []
    routed_count = 0

    for i, path in enumerate(image_paths):
        img = cv2.imread(str(path))
        if img is None:
            continue

        sev = SEVERITIES[i % len(SEVERITIES)]
        variants = [
            (img, "Clean"),
            (add_noise(img, severity=sev), "Noisy"),
            (add_blur(img, severity=sev), "Blurry"),
            (add_low_light(img, severity=sev), "Dark"),
        ]

        for v_img, true_label in variants:
            pred_label, went_to_dino = predict_from_array(router, v_img)
            y_true.append(true_label)
            y_pred.append(pred_label)
            if went_to_dino:
                routed_count += 1

        if (i + 1) % 20 == 0 or (i + 1) == len(image_paths):
            print(f"  Evaluated {i + 1}/{len(image_paths)} source images...")

    total = len(y_true)
    acc = accuracy_score(y_true, y_pred)

    print(f"\nRouted to DINOv2 Layer 2: {routed_count}/{total} ({routed_count / total * 100:.1f}%)")
    print(f"=== CASCADING ROUTER (DIV2K_valid_HR) | Accuracy: {acc * 100:.2f}% ===\n")
    print(classification_report(y_true, y_pred, digits=3))

    labels = ["Blurry", "Clean", "Dark", "Noisy"]
    print("Confusion Matrix (rows=true, cols=pred):", labels)
    print(confusion_matrix(y_true, y_pred, labels=labels))


if __name__ == "__main__":
    main()