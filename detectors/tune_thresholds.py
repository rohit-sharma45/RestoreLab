import sys
from pathlib import Path

import cv2
from sklearn.metrics import accuracy_score, f1_score

from cascade_router import CascadingRouter, extract_handcrafted_5

CLASSES = ["Blurry", "Clean", "Dark", "Noisy"]
DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "real_labelled"
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def collect_probs(router: CascadingRouter, root: Path):
    records = []
    for cls in CLASSES:
        cls_dir = root / cls
        if not cls_dir.exists():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() not in EXTS:
                continue
            img_bgr = cv2.imread(str(p))
            if img_bgr is None:
                continue

            h_feat = extract_handcrafted_5(img_bgr)
            rf_pred = str(router.rf_model.predict(h_feat)[0])
            rf_probs = {
                str(k): float(v)
                for k, v in zip(router.rf_model.classes_, router.rf_model.predict_proba(h_feat)[0])
            }

            dino_feat = router._extract_dino_layer2_mean_std(img_bgr)
            dino_probs = {
                str(k): float(v)
                for k, v in zip(router.dino_probe.classes_, router.dino_probe.predict_proba(dino_feat)[0])
            }

            records.append((cls, rf_pred, rf_probs, dino_probs))
    return records


def eval_pair(records, tau_rf: float, tau_dark: float):
    y_true, y_pred = [], []
    routed = 0
    for true_cls, rf_pred, rf_probs, dino_probs in records:
        y_true.append(true_cls)
        if rf_pred in {"Blurry", "Noisy"} and rf_probs[rf_pred] >= tau_rf:
            y_pred.append(rf_pred)
        elif rf_pred in {"Clean", "Dark"}:
            routed += 1
            p_clean = dino_probs.get("Clean", 0.0)
            p_dark = dino_probs.get("Dark", 0.0)
            total = p_clean + p_dark
            p_dark_norm = (p_dark / total) if total > 0 else 0.0
            y_pred.append("Dark" if p_dark_norm >= tau_dark else "Clean")
        else:
            routed += 1
            y_pred.append(max(dino_probs, key=dino_probs.get))

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
    dino_pct = (routed / len(records)) * 100.0
    return acc, f1, dino_pct


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    if not root.exists():
        raise FileNotFoundError(f"Folder not found: {root}")

    router = CascadingRouter()
    print(f"Extracting cached probabilities from {root}...")
    records = collect_probs(router, root)
    if not records:
        print("No images found.")
        return

    tau_rf_grid = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    tau_dark_grid = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]

    best = None
    results = []
    for tr in tau_rf_grid:
        for td in tau_dark_grid:
            acc, f1, dino_pct = eval_pair(records, tr, td)
            results.append((acc, f1, -dino_pct, tr, td, dino_pct))
            if best is None or (acc, f1, -dino_pct) > best[:3]:
                best = (acc, f1, -dino_pct, tr, td, dino_pct)

    print(f"\nEvaluated {len(results)} (tau_rf, tau_dark) pairs on {len(records)} image(s).\n")
    print(f"BEST PAIR -> tau_rf={best[3]:.2f}, tau_dark={best[4]:.2f}")
    print(f"  Accuracy : {best[0]*100:.2f}% | Macro F1 : {best[1]:.3f} | Routed to DINOv2 : {best[5]:.1f}%")

    print("\nTop 5 Pairs (sorted by Accuracy, Macro-F1, then lowest DINOv2 %):")
    for row in sorted(results, reverse=True)[:5]:
        print(
            f"  tau_rf={row[3]:.2f}, tau_dark={row[4]:.2f} | "
            f"Acc={row[0]*100:.2f}% | F1={row[1]:.3f} | DINOv2={row[5]:.1f}%"
        )


if __name__ == "__main__":
    main()