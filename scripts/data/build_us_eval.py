"""Set aside the U.S. subset: a fixed eval set plus a separate few-shot pool.

Usage:
    python scripts/data/build_us_eval.py --fewshot_pool 500 --seed 42

No model ever trains on us_eval. Only Experiment 3 (few-shot fine-tuning)
may draw from us_fewshot_pool. Fixing both now means the baseline, E2 and E3
are all scored on the exact same U.S. images.

Writes data/processed/{images,labels}/{us_eval,us_fewshot_pool},
configs/data/rdd_us_eval.yaml and data/processed/split_manifest_us.csv.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.constants import DATA_PROCESSED, DEFAULT_SEED, HOLDOUT_COUNTRY, PROJECT_ROOT
from src.dataset_utils import split_pairs
from _common import load_index, place_pairs, write_data_yaml, write_manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fewshot_pool", type=int, default=500,
                   help="Images reserved for E3 few-shot fine-tuning")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--copy", action="store_true")
    args = p.parse_args()

    index = load_index()
    if HOLDOUT_COUNTRY not in index:
        raise SystemExit("United_States not in index.csv. Download it and rerun voc_to_yolo.py.")
    pairs = index[HOLDOUT_COUNTRY]
    country_of = {img: HOLDOUT_COUNTRY for img, _ in pairs}

    # Stratified split: pool fraction = fewshot_pool / total, rest is eval
    frac = args.fewshot_pool / len(pairs)
    pool, eval_, _ = split_pairs(pairs, train_ratio=frac, val_ratio=1 - frac, seed=args.seed)

    place_pairs(eval_, "us_eval", country_of, link=not args.copy)
    place_pairs(pool, "us_fewshot_pool", country_of, link=not args.copy)
    print(f"U.S.: {len(pairs)} labeled images -> us_eval={len(eval_)}, us_fewshot_pool={len(pool)}")

    write_manifest(
        DATA_PROCESSED / "split_manifest_us.csv",
        [("us_eval", HOLDOUT_COUNTRY, i.name) for i, _ in eval_]
        + [("us_fewshot_pool", HOLDOUT_COUNTRY, i.name) for i, _ in pool],
    )
    # Ultralytics requires a 'train' key; it is not used when only validating.
    write_data_yaml(
        PROJECT_ROOT / "configs" / "data" / "rdd_us_eval.yaml",
        {"train": "images/train", "val": "images/us_eval", "test": "images/us_eval"},
    )
    print("Next: python scripts/data/verify_dataset.py")


if __name__ == "__main__":
    main()
