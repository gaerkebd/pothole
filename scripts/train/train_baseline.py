"""Train the baseline YOLOv8m model on foreign road damage data.

Usage:
    python scripts/train/train_baseline.py [--config configs/train/baseline.yaml]

Loads a COCO-pretrained YOLOv8m and fine-tunes it on the foreign
train split (~8K images) with default Ultralytics augmentation at 640px.
"""

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.constants import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description="Train baseline YOLO detector")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "train" / "baseline.yaml",
        help="Training config YAML",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "configs" / "data" / "rdd_baseline.yaml",
        help="Dataset config YAML",
    )
    args = parser.parse_args()

    # Load training config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model_name = cfg.pop("model", "yolov8m.pt")
    project = cfg.pop("project", str(PROJECT_ROOT / "runs"))
    name = cfg.pop("name", "baseline")

    print("=" * 60)
    print("BASELINE TRAINING")
    print("=" * 60)
    print(f"Model:   {model_name}")
    print(f"Data:    {args.data}")
    print(f"Config:  {args.config}")
    print(f"Output:  {project}/{name}")
    print(f"Params:  {cfg}")
    print("=" * 60)

    # Load COCO-pretrained model
    model = YOLO(model_name)

    # Train — Ultralytics handles everything:
    #   - Data loading and augmentation
    #   - Forward/backward pass
    #   - Validation after each epoch
    #   - Early stopping
    #   - Saving best/last weights
    results = model.train(
        data=str(args.data),
        project=project,
        name=name,
        **cfg,
    )

    print("\nTraining complete!")
    print(f"Best weights: {project}/{name}/weights/best.pt")
    print(f"Last weights: {project}/{name}/weights/last.pt")
    print("\nNext step: python scripts/eval/evaluate.py")


if __name__ == "__main__":
    main()
