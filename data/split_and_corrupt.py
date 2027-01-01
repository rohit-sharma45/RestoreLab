import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

# Ensure repo root is importable when running directly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.corruptions import add_blur, add_low_light, add_noise

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
SEVERITIES = ["mild", "moderate", "severe"]


def find_source_images(raw_dir: Path) -> List[Path]:
    """Recursively find unique source images in raw_dir."""
    imgs = sorted(
        [p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
    )
    return imgs


def add_gaussian_blur_ood(img_bgr: np.ndarray, severity: str = "moderate") -> np.ndarray:
    """Out-of-distribution Gaussian blur for separating OOD eval from matched eval."""
    k = {"mild": 5, "moderate": 9, "severe": 15}[severity]
    return cv2.GaussianBlur(img_bgr, (k, k), 0)


def save_variant(img_bgr: np.ndarray, out_dir: Path, cls_name: str, filename: str) -> None:
    cls_dir = out_dir / cls_name
    cls_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(cls_dir / filename), img_bgr)


def generate_split_corruptions(
    scenes: List[Path],
    split_out_dir: Path,
    rng: np.random.Generator,
    ood_gaussian_blur: bool = False,
) -> Dict[str, int]:
    """Generate Clean, Noisy, Blurry, and Dark variants for each source scene."""
    counts = {"Clean": 0, "Noisy": 0, "Blurry": 0, "Dark": 0}

    for idx, src_path in enumerate(scenes):
        img = cv2.imread(str(src_path))
        if img is None:
            continue

        stem = f"{idx:04d}_{src_path.stem}"
        sev = SEVERITIES[idx % len(SEVERITIES)]

        # Reproducible seed per image so runs are deterministic
        np.random.seed(int(rng.integers(0, 2**31 - 1)))

        # Clean
        save_variant(img, split_out_dir, "Clean", f"{stem}_clean.png")
        counts["Clean"] += 1

        # Noisy (matched)
        noisy = add_noise(img, severity=sev)
        save_variant(noisy, split_out_dir, "Noisy", f"{stem}_noisy_{sev}.png")
        counts["Noisy"] += 1

        # Blurry (matched motion blur vs OOD Gaussian blur)
        if ood_gaussian_blur:
            blurry = add_gaussian_blur_ood(img, severity=sev)
            blur_tag = f"gaussian_{sev}"
        else:
            blurry = add_blur(img, severity=sev)
            blur_tag = f"blur_{sev}"
        save_variant(blurry, split_out_dir, "Blurry", f"{stem}_{blur_tag}.png")
        counts["Blurry"] += 1

        # Dark (matched)
        dark = add_low_light(img, severity=sev)
        save_variant(dark, split_out_dir, "Dark", f"{stem}_dark_{sev}.png")
        counts["Dark"] += 1

    return counts


def main():
    parser = argparse.ArgumentParser(
        description="Split raw clean scenes into train/val/test BEFORE generating corruptions."
    )
    parser.add_argument(
        "--raw_dir",
        type=Path,
        default=REPO_ROOT / "data" / "raw",
        help="Directory containing original clean images.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=REPO_ROOT / "data" / "splits",
        help="Output directory for train / val / test_matched / test_ood folders.",
    )
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_ood", action="store_true", help="Skip generating test_ood.")
    parser.add_argument(
        "--clean_out", action="store_true", help="Delete existing out_dir before generating."
    )
    args = parser.parse_args()

    if not args.raw_dir.exists():
        raise FileNotFoundError(f"Raw directory not found: {args.raw_dir}")

    if args.train_ratio + args.val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be less than 1.0.")

    scenes = find_source_images(args.raw_dir)
    if len(scenes) < 3:
        raise ValueError(f"Need at least 3 source images in {args.raw_dir}, found {len(scenes)}.")

    if args.clean_out and args.out_dir.exists():
        shutil.rmtree(args.out_dir)

    # Shuffle original scenes ONCE before splitting
    py_rng = random.Random(args.seed)
    py_rng.shuffle(scenes)
    np_rng = np.random.default_rng(args.seed)

    n = len(scenes)
    n_train = max(1, int(round(n * args.train_ratio)))
    n_val = max(1, int(round(n * args.val_ratio)))
    # Ensure at least 1 scene remains for test
    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)

    train_scenes = scenes[:n_train]
    val_scenes = scenes[n_train : n_train + n_val]
    test_scenes = scenes[n_train + n_val :]

    print(f"Found {n} source scenes in {args.raw_dir}")
    print(f"Split -> train: {len(train_scenes)} | val: {len(val_scenes)} | test: {len(test_scenes)}\n")

    summary = {
        "seed": args.seed,
        "raw_dir": str(args.raw_dir),
        "splits": {},
    }

    for split_name, split_scenes, is_ood in [
        ("train", train_scenes, False),
        ("val", val_scenes, False),
        ("test_matched", test_scenes, False),
    ]:
        out_path = args.out_dir / split_name
        counts = generate_split_corruptions(split_scenes, out_path, np_rng, ood_gaussian_blur=is_ood)
        summary["splits"][split_name] = {
            "num_scenes": len(split_scenes),
            "scene_files": [p.name for p in split_scenes],
            "class_counts": counts,
        }
        print(f"  {split_name:<12}: {sum(counts.values())} images -> {out_path}")

    if not args.skip_ood:
        ood_path = args.out_dir / "test_ood"
        counts = generate_split_corruptions(test_scenes, ood_path, np_rng, ood_gaussian_blur=True)
        summary["splits"]["test_ood"] = {
            "num_scenes": len(test_scenes),
            "scene_files": [p.name for p in test_scenes],
            "class_counts": counts,
        }
        print(f"  {'test_ood':<12}: {sum(counts.values())} images -> {ood_path}")

    # Save manifest so every training, tuning, and eval script shares the exact same record
    manifest_path = args.out_dir / "split_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved split manifest to {manifest_path}")


if __name__ == "__main__":
    main()