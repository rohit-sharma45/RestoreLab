import argparse
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel

# Ensure repo root is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from detectors.cascade_router import (
    CHECKPOINT_DIR,
    CLASSES,
    DEFAULT_DINO_MODEL,
    DEFAULT_DINO_PROBE_PATH,
    DEFAULT_RF_PATH,
    extract_handcrafted_5,
)

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def extract_dino_layer2_mean_std(
    img_bgr: np.ndarray,
    processor,
    dino_model,
    device: str,
) -> np.ndarray:
    """Exact same Layer 2 patch-token mean + std extraction used in cascade_router.py."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    with torch.no_grad():
        inputs = processor(images=pil_img, return_tensors="pt").to(device)
        outputs = dino_model(**inputs, output_hidden_states=True)
        tokens = outputs.hidden_states[2][:, 1:, :]  # skip CLS token
        feat = torch.cat([tokens.mean(dim=1), tokens.std(dim=1)], dim=-1)
        return feat.squeeze(0).cpu().numpy()


def load_dataset_features(train_dir: Path, processor, dino_model, device: str):
    X_rf, X_dino, y = [], [], []

    for cls in CLASSES:
        cls_dir = train_dir / cls
        if not cls_dir.exists():
            print(f"[warn] Missing class folder: {cls_dir}")
            continue

        paths = sorted(
            p for p in cls_dir.iterdir()
            if p.suffix.lower() in EXTS and not p.stem.endswith("_restored")
        )
        print(f"  {cls:<6}: extracting features for {len(paths)} image(s)...")

        for p in paths:
            img_bgr = cv2.imread(str(p))
            if img_bgr is None:
                continue

            rf_feat = extract_handcrafted_5(img_bgr)[0]
            dino_feat = extract_dino_layer2_mean_std(img_bgr, processor, dino_model, device)

            X_rf.append(rf_feat)
            X_dino.append(dino_feat)
            y.append(cls)

    return np.array(X_rf, dtype=np.float32), np.array(X_dino, dtype=np.float32), np.array(y)


def main():
    parser = argparse.ArgumentParser(
        description="Train V2 Random Forest and DINOv2-Small Layer 2 probe using shared inference features."
    )
    parser.add_argument(
        "--train_dir",
        type=Path,
        default=REPO_ROOT / "data" / "splits" / "train",
    )
    parser.add_argument(
        "--rf_out",
        type=Path,
        default=DEFAULT_RF_PATH,
    )
    parser.add_argument(
        "--dino_out",
        type=Path,
        default=DEFAULT_DINO_PROBE_PATH,
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {args.train_dir}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Loading {DEFAULT_DINO_MODEL}...")

    processor = AutoImageProcessor.from_pretrained(DEFAULT_DINO_MODEL)
    dino_model = AutoModel.from_pretrained(DEFAULT_DINO_MODEL).to(device)
    dino_model.eval()

    t0 = time.perf_counter()
    print(f"\nExtracting features from {args.train_dir}...")
    X_rf, X_dino, y = load_dataset_features(args.train_dir, processor, dino_model, device)
    print(f"Done in {time.perf_counter() - t0:.1f}s | Samples: {len(y)} | RF shape: {X_rf.shape} | DINO shape: {X_dino.shape}")

    # 1. Stage 1: Random Forest on shared 5 handcrafted features
    rf = RandomForestClassifier(
        n_estimators=200,
        random_state=args.seed,
        class_weight="balanced",
        n_jobs=-1,
    )
    rf.fit(X_rf, y)
    rf_train_acc = accuracy_score(y, rf.predict(X_rf))
    joblib.dump(rf, args.rf_out)
    print(f"\nSaved RF checkpoint    -> {args.rf_out} (train acc={rf_train_acc*100:.2f}%)")

    # 2. Stage 2: Scaled Logistic Regression probe on DINOv2-Small Layer 2 patch mean+std
    dino_probe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000, random_state=args.seed),
    )
    dino_probe.fit(X_dino, y)
    dino_train_acc = accuracy_score(y, dino_probe.predict(X_dino))
    joblib.dump(dino_probe, args.dino_out)
    print(f"Saved DINOv2 probe     -> {args.dino_out} (train acc={dino_train_acc*100:.2f}%)")


if __name__ == "__main__":
    main()