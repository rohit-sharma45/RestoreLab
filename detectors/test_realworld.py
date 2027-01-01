import sys
from pathlib import Path

from cascade_router import CascadingRouter

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "real_test"


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    images = sorted([p for p in folder.iterdir() if p.suffix.lower() in exts])
    if not images:
        print(f"No images found in {folder}. Drop 5-10 real photos in there and re-run.")
        return

    router = CascadingRouter()
    print(f"\nRunning CascadingRouter on {len(images)} real-world image(s) from {folder}\n")
    print("=" * 90)

    for img_path in images:
        res = router.predict(img_path)
        stage = "Stage 2 (DINOv2)" if res.get("routed_to_dino") else "Stage 1 (RF direct)"
        print(f"FILE: {img_path.name}")
        print(f"  FINAL      : {res['final_label']} (conf={res['confidence']:.3f}) via {stage}")
        print(f"  ROUTE      : {res.get('route', 'N/A')}")
        print(f"  STAGE 1 RF : {res.get('stage1_pred', res.get('stage1_rf_label', 'N/A'))}")
        if "stage1_rf_probs" in res:
            print(f"  RF PROBS   : {res['stage1_rf_probs']}")
        if "stage2_dino_cd_probs" in res:
            print(f"  STAGE 2 C/D: {res['stage2_dino_cd_probs']}")
        if "stage2_dino_all_probs" in res:
            print(f"  STAGE 2 ALL: {res['stage2_dino_all_probs']}")
        print("-" * 90)


if __name__ == "__main__":
    main()