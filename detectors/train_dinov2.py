from pathlib import Path
import sys
import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from transformers import AutoImageProcessor, AutoModel

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from data.corruptions import add_noise, add_blur, add_low_light

TRAIN_DIR = ROOT_DIR / "data" / "raw" / "DIV2K" / "DIV2K_train_HR"
VALID_DIR = ROOT_DIR / "data" / "raw" / "DIV2K" / "DIV2K_valid_HR"
MODEL_PATH = ROOT_DIR / "detectors" / "dinov2_linear_probe.joblib"

SEVERITIES = ["mild", "moderate", "severe"]
BACKBONE_NAME = "facebook/dinov2-base"

# Use GPU if available, otherwise fall back to CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def extract_dinov2_embedding(img_bgr: np.ndarray, processor, model) -> np.ndarray:
    """Convert an OpenCV BGR image into a 768-dim frozen DINOv2 [CLS] vector."""
    # OpenCV loads BGR; Hugging Face / PIL expect RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    inputs = processor(images=pil_img, return_tensors="pt").to(DEVICE)

    # Disable gradient tracking because we are NOT training DINOv2 (saves RAM & time)
    with torch.no_grad():
        outputs = model(**inputs)
        # Take the [CLS] token (index 0) representing the entire image
        cls_token = outputs.last_hidden_state[:, 0, :]

    return cls_token.squeeze(0).cpu().numpy()


def build_dataset(folder: Path, processor, model, max_images: int = None):
    image_paths = sorted(
        [p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )
    if max_images is not None:
        image_paths = image_paths[:max_images]

    X, y = [], []

    for i, path in enumerate(image_paths):
        img = cv2.imread(str(path))
        if img is None:
            continue

        sev = SEVERITIES[i % len(SEVERITIES)]

        X.append(extract_dinov2_embedding(img, processor, model))
        y.append("Clean")

        X.append(extract_dinov2_embedding(add_noise(img, severity=sev), processor, model))
        y.append("Noisy")

        X.append(extract_dinov2_embedding(add_blur(img, severity=sev), processor, model))
        y.append("Blurry")

        X.append(extract_dinov2_embedding(add_low_light(img, severity=sev), processor, model))
        y.append("Dark")

    return np.array(X), np.array(y)


def main():
    print(f"Loading {BACKBONE_NAME} on {DEVICE}...")
    processor = AutoImageProcessor.from_pretrained(BACKBONE_NAME)
    model = AutoModel.from_pretrained(BACKBONE_NAME).to(DEVICE)
    model.eval()

    print("Extracting DINOv2 embeddings for DIV2K_train_HR...")
    X_train, y_train = build_dataset(TRAIN_DIR, processor, model, max_images=100)

    print("Extracting DINOv2 embeddings for DIV2K_valid_HR...")
    X_val, y_val = build_dataset(VALID_DIR, processor, model, max_images=50)

    # Linear probe: simple, fast classifier on top of frozen 768-dim features
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_val)
    print(f"\nDINOv2 Linear Probe Accuracy: {accuracy_score(y_val, preds) * 100:.2f}%\n")
    print(classification_report(y_val, preds, digits=3))

    joblib.dump(clf, MODEL_PATH)
    print(f"Saved linear probe to: {MODEL_PATH}")


if __name__ == "__main__":
    main()