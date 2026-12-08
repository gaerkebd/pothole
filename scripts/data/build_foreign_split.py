"""Build the foreign (non-U.S.) train/val/test splits used by every experiment.

Usage:
    python scripts/data/build_foreign_split.py --n_total 10000 --seed 42

Steps:
  1. Pool all labeled images from the training countries that were downloaded
     (Japan, India, Czech, Norway, China_MotorBike; China_Drone is excluded).
  2. Subsample n_total images, keeping the ratio of damaged vs clean images
     (src.dataset_utils.stratified_subsample).
  3. Split 80/10/10 into train/val/test, again stratified on damaged vs clean.

Writes data/processed/{images,labels}/{train,val,test}, the dataset config
configs/data/rdd_baseline.yaml, and data/processed/split_manifest_foreign.csv
(which image went where; keep this for the report).
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.constants import DATA_PROCESSED, DEFAULT_SEED, HOLDOUT_COUNTRY, PROJECT_ROOT, TRAIN_COUNTRIES
from src.dataset_utils import split_pairs, stratified_subsample
from _common import load_index, place_pairs, write_data_yaml, write_manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_total", type=int, default=10000)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--copy", action="store_true", help="Copy images instead of symlinking")
    args = p.parse_args()

    index = load_index()
    countries = [c for c in TRAIN_COUNTRIES if c in index]
    missing = [c for c in TRAIN_COUNTRIES if c not in index]
    if missing:
        print(f"Note: not downloaded, so not used: {', '.join(missing)}")
    if HOLDOUT_COUNTRY in countries:
        raise SystemExit("U.S. must never be in the foreign pool")

    pairs, country_of = [], {}
    for c in countries:
        for img, lbl in index[c]:
            pairs.append((img, lbl))
            country_of[img] = c
    print(f"Foreign pool: {len(pairs)} labeled images from {', '.join(countries)}")

    sampled = stratified_subsample(pairs, args.n_total, seed=args.seed)
    train, val, test = split_pairs(sampled, train_ratio=0.8, val_ratio=0.1, seed=args.seed)

    manifest = []
    for name, split in (("train", train), ("val", val), ("test", test)):
        place_pairs(split, name, country_of, link=not args.copy)
        by_c = Counter(country_of[i] for i, _ in split)
        print(f"  {name:5s} {len(split):6d}  " + "  ".join(f"{c}={by_c[c]}" for c in countries))
        manifest += [(name, country_of[i], i.name) for i, _ in split]

    write_manifest(DATA_PROCESSED / "split_manifest_foreign.csv", manifest)
    write_data_yaml(
        PROJECT_ROOT / "configs" / "data" / "rdd_baseline.yaml",
        {"train": "images/train", "val": "images/val", "test": "images/test"},
    )
    print("Next: python scripts/data/build_us_eval.py")


if __name__ == "__main__":
    main()
