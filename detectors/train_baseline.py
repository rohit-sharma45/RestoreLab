from pathlib import Path
import sys
import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# Make sure Python can find data/ and detectors/ when running this script directly
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from data.corruptions import add_noise, add_blur, add_low_light
from detectors.handcrafted import extract_features

TRAIN_DIR = ROOT_DIR / "data" / "raw" / "DIV2K" / "DIV2K_train_HR"
VALID_DIR = ROOT_DIR / "data" / "raw" / "DIV2K" / "DIV2K_valid_HR"
MODEL_PATH = ROOT_DIR / "detectors" / "rf_baseline.joblib"

SEVERITIES = ["mild", "moderate", "severe"]
CLASSES = ["Clean", "Noisy", "Blurry", "Dark"]


def build_dataset(folder: Path, max_images: int = None):
    """Load images from folder and generate Clean, Noisy, Blurry, Dark samples."""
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

        # 1. Clean sample (no corruption)
        X.append(list(extract_features(img).values()))
        y.append("Clean")

        # 2. Pick a severity level (rotates mild -> moderate -> severe evenly)
        sev = SEVERITIES[i % len(SEVERITIES)]

        # 3. Corrupted samples using data/corruptions.py
        X.append(list(extract_features(add_noise(img, severity=sev)).values()))
        y.append("Noisy")

        X.append(list(extract_features(add_blur(img, severity=sev)).values()))
        y.append("Blurry")

        X.append(list(extract_features(add_low_light(img, severity=sev)).values()))
        y.append("Dark")

    return np.array(X), np.array(y)


def main():
    # Start with 100 train images (= 400 samples) and 50 valid images (= 200 samples)
    # so it finishes fast on your laptop. Later, set max_images=None to use all 800/100!
    print("Building training set from DIV2K_train_HR...")
    X_train, y_train = build_dataset(TRAIN_DIR, max_images=None)

    print("Building validation set from DIV2K_valid_HR...")
    X_val, y_val = build_dataset(VALID_DIR, max_images=None)

    print(f"Train samples: {len(X_train)} | Validation samples: {len(X_val)}")

    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_val)
    print(f"\nValidation Accuracy: {accuracy_score(y_val, preds) * 100:.2f}%\n")
    print(classification_report(y_val, preds, digits=3))

    # Save the trained model so we can test it on test2.jpg or any new photo
    joblib.dump(clf, MODEL_PATH)
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()