import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from restorers.runners import RestoreLabPipeline

DATA_DIR = REPO_ROOT / "data" / "real_labelled"
OUT_DIR = REPO_ROOT / "outputs" / "baseline_strips"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["Blurry", "Clean", "Dark", "Noisy"]


def make_side_by_side(before_bgr: np.ndarray, after_bgr: np.ndarray, label_text: str) -> np.ndarray:
    h, w = before_bgr.shape[:2]
    strip = np.hstack([before_bgr, after_bgr])
    cv2.putText(strip, "BEFORE", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.putText(strip, f"AFTER ({label_text})", (w + 15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return strip


def main():
    pipe = RestoreLabPipeline()

    detect_times, restore_times, total_times = [], [], []
    route_counts = Counter()
    correct = 0
    total = 0

    for true_cls in CLASSES:
        cls_dir = DATA_DIR / true_cls
        if not cls_dir.exists():
            continue

        images = sorted([p for p in cls_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
        for idx, img_path in enumerate(images):
            if img_path.stem.endswith("_restored"):
                continue

            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue

            res = pipe.run(img_bgr)
            total += 1
            if res["label"] == true_cls:
                correct += 1

            route_counts[res["route"]] += 1
            detect_times.append(res["detect_ms"])
            restore_times.append(res["restore_ms"])
            total_times.append(res["total_ms"])

            # Save the first 2 side-by-side strips per class for visual inspection
            if idx < 2:
                strip = make_side_by_side(img_bgr, res["image"], f"{res['label']} | {res['route']}")
                cv2.imwrite(str(OUT_DIR / f"{true_cls}_{img_path.stem}_strip.png"), strip)

    print("=" * 65)
    print(f"RestoreLab End-to-End Baseline Benchmark ({total} images)")
    print("=" * 65)
    print(f"Detection Accuracy : {correct}/{total} ({100.0 * correct / max(total, 1):.2f}%)")
    print(f"Routes Used        : {dict(route_counts)}")
    print(f"Avg Detect Latency : {np.mean(detect_times):.1f} ms")
    print(f"Avg Restore Latency: {np.mean(restore_times):.1f} ms")
    print(f"Avg Total Latency  : {np.mean(total_times):.1f} ms")
    print(f"Before/After Strips: {OUT_DIR}")


if __name__ == "__main__":
    main()