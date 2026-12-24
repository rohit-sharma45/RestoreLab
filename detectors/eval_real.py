import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from cascade_router import CascadingRouter

CLASSES = ["Blurry", "Clean", "Dark", "Noisy"]
DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "real_labelled"
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    if not root.exists():
        raise FileNotFoundError(
            f"Folder not found: {root}\n"
            "Create subfolders Blurry, Clean, Dark, Noisy inside it and add ~15-25 images each."
        )

    samples = []
    for cls in CLASSES:
        cls_dir = root / cls
        if not cls_dir.exists():
            print(f"[WARN] Missing class folder: {cls_dir}")
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in EXTS:
                samples.append((p, cls))

    if not samples:
        print(f"No images found inside {root}")
        return

    router = CascadingRouter()
    y_true, y_pred = [], []
    mode_counts = {"stage1_direct": 0, "clean_vs_dark": 0, "all_4_classes": 0}
    errors = []

    print(f"\nEvaluating CascadingRouter on {len(samples)} labelled image(s) from {root}...\n")
    for img_path, label in samples:
        res = router.predict(img_path)
        pred = res["final_label"]
        y_true.append(label)
        y_pred.append(pred)

        if not res["routed_to_dino"]:
            mode_counts["stage1_direct"] += 1
        else:
            mode_counts[res["stage2_mode"]] += 1

        if pred != label:
            errors.append((img_path.name, label, pred, res["confidence"], res["stage2_mode"] or "stage1"))

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
    total = len(samples)

    print("=" * 72)
    print(f"Accuracy  : {acc * 100:.2f}% ({sum(t == p for t, p in zip(y_true, y_pred))}/{total})")
    print(f"Macro F1  : {macro_f1:.3f}")
    print(
        f"Routing   : Stage1 direct={mode_counts['stage1_direct']} ({mode_counts['stage1_direct']/total*100:.1f}%) | "
        f"C/D={mode_counts['clean_vs_dark']} ({mode_counts['clean_vs_dark']/total*100:.1f}%) | "
        f"All-4={mode_counts['all_4_classes']} ({mode_counts['all_4_classes']/total*100:.1f}%)"
    )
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
        for name, true_c, pred_c, conf, path in errors[:20]:
            print(f"  - {name}: true={true_c} -> pred={pred_c} (conf={conf:.3f}, via {path})")


if __name__ == "__main__":
    main()