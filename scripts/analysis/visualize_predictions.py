"""Save a few U.S. test images with predicted boxes, for the slides.

    python scripts/analysis/visualize_predictions.py --weights best.pt --out results/baseline/us_examples --n 12
Picks U.S. eval images that contain potholes first, then others (seeded).
"""
import argparse
import random
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.constants import DATA_PROCESSED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    img_dir, lbl_dir = DATA_PROCESSED / "images/us_eval", DATA_PROCESSED / "labels/us_eval"
    imgs = sorted(img_dir.iterdir())
    has_pot = [p for p in imgs if any(l.split()[:1] == ["3"] for l in
               (lbl_dir / f"{p.stem}.txt").read_text().splitlines())]
    rng = random.Random(42)
    rng.shuffle(has_pot)
    others = [p for p in imgs if p not in set(has_pot)]
    rng.shuffle(others)
    pick = has_pot[: a.n // 2] + others[: a.n - min(len(has_pot), a.n // 2)]
    a.out.mkdir(parents=True, exist_ok=True)
    model = YOLO(a.weights)
    for p in pick:
        r = model.predict(str(p), conf=a.conf, verbose=False)[0]
        r.save(filename=str(a.out / f"{p.stem}.jpg"))
    print(f"Saved {len(pick)} images to {a.out}")


if __name__ == "__main__":
    main()
