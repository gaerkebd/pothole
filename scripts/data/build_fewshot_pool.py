"""Build the E3 few-shot training sets from the U.S. few-shot pool.

Usage:
    python scripts/data/build_fewshot_pool.py --seed 42

The 500-image pool from build_us_eval.py is split once, seeded:
  - us_fewshot_val : 100 U.S. images used only to pick the best epoch
  - us_fewshot_400 : the other 400 images
  - us_fewshot_100 : 100 images drawn from us_fewshot_400
No image from us_eval is ever used, so E3 is scored on the same U.S. images as E1 and E2.

Writes configs/data/rdd_e3_100.yaml and configs/data/rdd_e3_400.yaml.
"""

import argparse
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.constants import DATA_PROCESSED, DEFAULT_SEED, PROJECT_ROOT
from _common import write_data_yaml


def copy_split(stems, src, name):
    for kind in ("images", "labels"):
        d = DATA_PROCESSED / kind / name
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    for stem, img in stems:
        dst = DATA_PROCESSED / "images" / name / img.name
        target = img.resolve() if img.is_symlink() else img
        dst.symlink_to(target)
        lbl = DATA_PROCESSED / "labels" / src / f"{stem}.txt"
        shutil.copy2(lbl, DATA_PROCESSED / "labels" / name / f"{stem}.txt")


def potholes(stems, src):
    n = 0
    for stem, _ in stems:
        for line in (DATA_PROCESSED / "labels" / src / f"{stem}.txt").read_text().splitlines():
            if line.split() and line.split()[0] == "3":
                n += 1
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--n_val", type=int, default=100)
    args = p.parse_args()

    src = "us_fewshot_pool"
    img_dir = DATA_PROCESSED / "images" / src
    if not img_dir.exists():
        raise SystemExit("us_fewshot_pool missing. Run scripts/data/build_us_eval.py first.")
    stems = sorted((f.stem, f) for f in img_dir.iterdir())
    rng = random.Random(args.seed)
    rng.shuffle(stems)
    val, rest = stems[:args.n_val], stems[args.n_val:]
    small = rest[:100]

    copy_split(val, src, "us_fewshot_val")
    for n, part in ((100, small), (len(rest), rest)):
        name = f"us_fewshot_{n}"
        copy_split(part, src, name)
        write_data_yaml(PROJECT_ROOT / "configs" / "data" / f"rdd_e3_{n}.yaml",
                        {"train": f"images/{name}", "val": "images/us_fewshot_val",
                         "test": "images/us_eval"})
        print(f"{name}: {len(part)} images, {potholes(part, src)} pothole boxes")
    print(f"us_fewshot_val: {len(val)} images, {potholes(val, src)} pothole boxes")


if __name__ == "__main__":
    main()
