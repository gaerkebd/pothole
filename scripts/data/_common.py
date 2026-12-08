"""Helpers shared by the split-building scripts."""

import csv
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

from src.constants import CLASS_NAMES, DATA_PROCESSED, PROJECT_ROOT


def load_index(index_path: Path = DATA_PROCESSED / "index.csv") -> Dict[str, List[Tuple[Path, Path]]]:
    """Return {country: [(image, label), ...]} from index.csv."""
    if not index_path.exists():
        raise SystemExit(f"{index_path} not found. Run scripts/data/voc_to_yolo.py first.")
    by_country: Dict[str, List[Tuple[Path, Path]]] = {}
    with open(index_path) as f:
        for row in csv.DictReader(f):
            by_country.setdefault(row["country"], []).append((Path(row["image"]), Path(row["label"])))
    # Sort so the seeded sampling gives the same split on every machine,
    # no matter what order the zip extraction left the files in.
    return {c: sorted(v) for c, v in by_country.items()}


def place_pairs(pairs, split: str, country_of: Dict[Path, str], link: bool = True,
                root: Path = DATA_PROCESSED) -> int:
    """Put pairs in <root>/images/<split> and <root>/labels/<split>.

    Images are symlinked by default (fast, no extra disk). File names are
    prefixed with the country when they aren't already, so names can't collide.
    """
    img_dir = root / "images" / split
    lbl_dir = root / "labels" / split
    for d in (img_dir, lbl_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    for img, lbl in pairs:
        country = country_of[img]
        stem = img.stem if img.stem.startswith(country) else f"{country}_{img.stem}"
        dst_img = img_dir / f"{stem}{img.suffix.lower()}"
        if link:
            os.symlink(img, dst_img)
        else:
            shutil.copy2(img, dst_img)
        shutil.copy2(lbl, lbl_dir / f"{stem}.txt")
    return len(pairs)


def write_data_yaml(path: Path, splits: Dict[str, str], root: Path = DATA_PROCESSED) -> None:
    """Write an Ultralytics dataset YAML with absolute paths."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {"path": str(root.resolve()), **splits,
           "names": {i: n for i, n in enumerate(CLASS_NAMES)}}
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"Wrote {path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path}")


def write_manifest(path: Path, rows) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "country", "image"])
        w.writerows(rows)
