from pathlib import Path
import sys
import cv2
import joblib
import numpy as np

# Add project root to Python's search path so we can import detectors/
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from detectors.handcrafted import extract_features

MODEL_PATH = ROOT_DIR / "detectors" / "rf_baseline.joblib"


def predict_image(image_path: str):
    clf = joblib.load(MODEL_PATH)

    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image at {image_path}")
        return

    # Extract handcrafted features and convert dict -> 2D array (1 row, N columns)
    feats = list(extract_features(img).values())
    X = np.array([feats])

    pred = clf.predict(X)[0]
    probs = clf.predict_proba(X)[0]

    print(f"\nImage: {image_path}")
    print(f"Predicted class: {pred}\n")
    print("Confidence breakdown:")
    for label, prob in zip(clf.classes_, probs):
        print(f"  {label:<8}: {prob * 100:5.1f}%")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python detectors\\predict_one.py <path_to_image>")
        sys.exit(1)

    predict_image(sys.argv[1])