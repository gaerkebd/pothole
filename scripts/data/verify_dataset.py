"""Sanity-check the processed splits before training.

Usage:
    python scripts/data/verify_dataset.py

Checks every split for: image/label pairing, label format (5 columns, class
id in range, coordinates in [0, 1]), unreadable images (on a sample), and
overlap between splits. Prints a class-distribution table and saves it to
data/processed/dataset_summary.json (handy for the report's Data section).
Exits non-zero if anything is wrong.
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.constants import CLASS_NAMES, DATA_PROCESSED, NUM_CLASSES

SPLITS = ["train", "val", "test", "us_eval", "us_fewshot_pool"]


def check_split(name: str, errors: list) -> dict:
    img_dir = DATA_PROCESSED / "images" / name
    lbl_dir = DATA_PROCESSED / "labels" / name
    if not img_dir.exists():
        return {}
    images = sorted(img_dir.iterdir())
    counts, n_empty = Counter(), 0

    for img in images:
        lbl = lbl_dir / f"{img.stem}.txt"
        if not lbl.exists():
            errors.append(f"{name}: missing label for {img.name}")
            continue
        lines = [l.split() for l in lbl.read_text().splitlines() if l.strip()]
        if not lines:
            n_empty += 1
        for parts in lines:
            if len(parts) != 5:
                errors.append(f"{name}: bad line in {lbl.name}: {parts}")
                continue
            c = int(parts[0])
            xywh = [float(v) for v in parts[1:]]
            if not 0 <= c < NUM_CLASSES:
                errors.append(f"{name}: class {c} out of range in {lbl.name}")
            if not all(0 <= v <= 1 for v in xywh):
                errors.append(f"{name}: coords outside [0,1] in {lbl.name}")
            counts[c] += 1

    for img in random.Random(0).sample(images, min(50, len(images))):
        try:
            with Image.open(img) as im:
                im.verify()
        except Exception as e:
            errors.append(f"{name}: unreadable image {img.name}: {e}")

    return {
        "images": len(images),
        "clean_images": n_empty,
        "boxes": {CLASS_NAMES[c]: counts[c] for c in range(NUM_CLASSES)},
    }


def main():
    errors, summary = [], {}
    for s in SPLITS:
        info = check_split(s, errors)
        if info:
            summary[s] = info

    names = {s: {p.stem for p in (DATA_PROCESSED / "images" / s).iterdir()} for s in summary}
    for i, a in enumerate(summary):
        for b in list(summary)[i + 1:]:
            overlap = names[a] & names[b]
            if overlap:
                errors.append(f"{len(overlap)} images in both {a} and {b}")

    short = ["D00", "D10", "D20", "D40"]
    print(f"{'split':16s}{'images':>8s}{'clean':>8s}" + "".join(f"{s:>8s}" for s in short))
    for s, info in summary.items():
        print(f"{s:16s}{info['images']:8d}{info['clean_images']:8d}"
              + "".join(f"{info['boxes'][n]:8d}" for n in CLASS_NAMES))

    out = DATA_PROCESSED / "dataset_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out}")

    if errors:
        print(f"\n{len(errors)} problem(s):")
        for e in errors[:30]:
            print("  -", e)
        sys.exit(1)
    print("All checks passed. Next: python scripts/train/train_baseline.py")


if __name__ == "__main__":
    main()
