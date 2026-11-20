"""Utilities for splitting, subsampling, and organizing dataset files."""

import random
import shutil
from pathlib import Path
from typing import List, Tuple, Optional
from collections import defaultdict

from src.constants import CLASS_MAP


def has_annotations(label_path: Path) -> bool:
    """Check if a YOLO label file has any annotations (non-empty)."""
    if not label_path.exists():
        return False
    return label_path.stat().st_size > 0


def get_image_label_pairs(
    image_dir: Path,
    label_dir: Path,
    image_exts: Tuple[str, ...] = (".jpg", ".jpeg", ".png"),
) -> List[Tuple[Path, Path]]:
    """Find all (image, label) pairs. Label may not exist for some images."""
    pairs = []
    for img_path in sorted(image_dir.iterdir()):
        if img_path.suffix.lower() not in image_exts:
            continue
        label_path = label_dir / (img_path.stem + ".txt")
        pairs.append((img_path, label_path))
    return pairs


def stratified_subsample(
    pairs: List[Tuple[Path, Path]],
    n: int,
    seed: int = 42,
) -> List[Tuple[Path, Path]]:
    """Subsample pairs while preserving the ratio of annotated vs clean images.

    Args:
        pairs: list of (image_path, label_path) tuples
        n: target number of samples
        seed: random seed
    """
    if n >= len(pairs):
        return pairs

    rng = random.Random(seed)

    annotated = [p for p in pairs if has_annotations(p[1])]
    clean = [p for p in pairs if not has_annotations(p[1])]

    # Proportional sampling
    ratio = len(annotated) / len(pairs) if pairs else 0.5
    n_annotated = round(n * ratio)
    n_clean = n - n_annotated

    # Clamp to available counts
    n_annotated = min(n_annotated, len(annotated))
    n_clean = min(n_clean, len(clean))

    sampled = rng.sample(annotated, n_annotated) + rng.sample(clean, n_clean)
    rng.shuffle(sampled)
    return sampled


def split_pairs(
    pairs: List[Tuple[Path, Path]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List, List, List]:
    """Split pairs into train/val/test, stratified by has-annotation.

    Args:
        pairs: list of (image_path, label_path) tuples
        train_ratio: fraction for training
        val_ratio: fraction for validation (test = 1 - train - val)
        seed: random seed

    Returns:
        (train_pairs, val_pairs, test_pairs)
    """
    rng = random.Random(seed)

    annotated = [p for p in pairs if has_annotations(p[1])]
    clean = [p for p in pairs if not has_annotations(p[1])]

    def _split_group(group):
        rng.shuffle(group)
        n = len(group)
        n_train = round(n * train_ratio)
        n_val = round(n * val_ratio)
        return group[:n_train], group[n_train:n_train + n_val], group[n_train + n_val:]

    a_train, a_val, a_test = _split_group(annotated)
    c_train, c_val, c_test = _split_group(clean)

    train = a_train + c_train
    val = a_val + c_val
    test = a_test + c_test

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)

    return train, val, test


def copy_pairs_to_split(
    pairs: List[Tuple[Path, Path]],
    dest_images: Path,
    dest_labels: Path,
) -> int:
    """Copy image+label pairs to destination directories.

    Returns:
        Number of pairs copied.
    """
    dest_images.mkdir(parents=True, exist_ok=True)
    dest_labels.mkdir(parents=True, exist_ok=True)

    count = 0
    for img_path, label_path in pairs:
        shutil.copy2(img_path, dest_images / img_path.name)
        if label_path.exists():
            shutil.copy2(label_path, dest_labels / label_path.name)
        else:
            # Create empty label file for clean-road images
            (dest_labels / (img_path.stem + ".txt")).touch()
        count += 1

    return count


def count_class_distribution(label_dir: Path) -> dict:
    """Count instances of each class in a label directory."""
    counts = defaultdict(int)
    total_files = 0
    empty_files = 0

    for label_path in sorted(label_dir.glob("*.txt")):
        total_files += 1
        if label_path.stat().st_size == 0:
            empty_files += 1
            continue
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    counts[class_id] += 1

    return {
        "total_files": total_files,
        "empty_files": empty_files,
        "class_counts": dict(counts),
    }
