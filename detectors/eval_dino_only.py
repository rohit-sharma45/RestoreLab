import sys
from pathlib import Path

import cv2
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from cascade_router import CascadingRouter

CLASSES = ["Blurry", "Clean", "Dark", "Noisy"]
DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "real_labelled"
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    if not root.exists():
        raise FileNotFoundError(f"Folder not found: {root}")

    samples = []
    for cls in CLASSES:
        cls_dir = root / cls
        if not cls_dir.exists():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in EXTS:
                samples.append((p, cls))

    if not samples:
        print(f"No images found inside {root}")
        return

    router = CascadingRouter()
    y_true, y_pred = [], []
    errors = []

    print(f"\nEvaluating DINOv2 ONLY (all 4 classes) on {len(samples)} image(s) from {root}...\n")
    for img_path, label in samples:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        dino_feat = router._extract_dino_layer2_mean_std(img_bgr)
        probs = {
            str(k): float(v)
            for k, v in zip(router.dino_probe.classes_, router.dino_probe.predict_proba(dino_feat)[0])
        }
        pred = max(probs, key=probs.get)
        conf = probs[pred]

        y_true.append(label)
        y_pred.append(pred)

        if pred != label:
            errors.append((img_path.name, label, pred, conf))

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
    total = len(y_true)

    print("=" * 72)
    print(f"DINOv2-Only Accuracy : {acc * 100:.2f}% ({sum(t == p for t, p in zip(y_true, y_pred))}/{total})")
    print(f"DINOv2-Only Macro F1 : {macro_f1:.3f}")
    print("=" * 72)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, labels=CLASSES, digits=3, zero_division=0))

    print("Confusion Matrix (rows=true, cols=pred):")
    print(f"{'':>8}" + "".join(f"{c:>8}" for c in CLASSES))
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    for cls, row in zip(CLASSES, cm):
        print(f"{cls:>8}" + "".join(f"{v:>8}" for v in row))

    if errors:
        print(f"\nMisclassified ({len(errors)}):")
        for name, true_c, pred_c, conf in errors:
            print(f"  - {name}: true={true_c} -> pred={pred_c} (conf={conf:.3f})")


if __name__ == "__main__":
    main()