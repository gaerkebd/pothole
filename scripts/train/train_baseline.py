"""Train the baseline YOLOv8 model on foreign road damage data.

Usage:
    python scripts/train/train_baseline.py
    python scripts/train/train_baseline.py --config configs/train/baseline_fast.yaml
    python scripts/train/train_baseline.py --project /content/drive/MyDrive/pothole_runs
    python scripts/train/train_baseline.py --project /content/drive/MyDrive/pothole_runs --resume

Loads a COCO-pretrained YOLOv8 and fine-tunes it on the foreign train split
(~8K images) with default Ultralytics augmentation at 640px.

Colab tip: pass --project pointing into Google Drive. Ultralytics saves
last.pt after every epoch, so if the runtime disconnects you can rerun the
same command with --resume and it continues from the last finished epoch.
"""

import argparse
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.constants import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description="Train baseline YOLO detector")
    parser.add_argument("--config", type=Path,
                        default=PROJECT_ROOT / "configs" / "train" / "baseline.yaml",
                        help="Training config YAML")
    parser.add_argument("--data", type=Path,
                        default=PROJECT_ROOT / "configs" / "data" / "rdd_baseline.yaml",
                        help="Dataset config YAML (made by build_foreign_split.py)")
    parser.add_argument("--project", type=str, default=None,
                        help="Where runs are saved (overrides config). Use a Drive path on Colab.")
    parser.add_argument("--name", type=str, default=None, help="Run name (overrides config)")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--model", type=str, default=None, help="Override model, e.g. yolov8s.pt")
    parser.add_argument("--device", type=str, default=None, help="e.g. 0 or cpu")
    parser.add_argument("--resume", action="store_true",
                        help="Continue an interrupted run from <project>/<name>/weights/last.pt")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f) or {}

    model_name = args.model or cfg.pop("model", "yolov8m.pt")
    cfg.pop("model", None)
    project = args.project or cfg.pop("project", str(PROJECT_ROOT / "runs"))
    cfg.pop("project", None)
    name = args.name or cfg.pop("name", "baseline")
    cfg.pop("name", None)
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.device:
        cfg["device"] = args.device
    project = str(Path(project).resolve())  # Ultralytics nests relative paths under runs/detect

    last = Path(project) / name / "weights" / "last.pt"

    print("=" * 60)
    print("BASELINE TRAINING" + ("  (RESUMING)" if args.resume else ""))
    print("=" * 60)
    print(f"Model:   {model_name}")
    print(f"Data:    {args.data}")
    print(f"Config:  {args.config}")
    print(f"Output:  {project}/{name}")
    print(f"Params:  {cfg}")
    print("=" * 60)

    if args.resume:
        if not last.exists():
            sys.exit(f"Nothing to resume: {last} not found")
        import torch
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        if ckpt.get("epoch", -1) == -1:
            # Finished runs store epoch=-1. Resuming one makes Ultralytics start a
            # brand-new default run elsewhere, so stop here instead.
            sys.exit(f"{project}/{name} already finished training. Nothing to resume.")
        print(f"Resuming after epoch {ckpt['epoch'] + 1}")
        YOLO(str(last)).train(resume=True)
    else:
        if last.exists():
            sys.exit(f"{last} already exists. Use --resume to continue it, or --name for a new run.")
        if not args.data.exists():
            sys.exit(f"{args.data} not found. Run scripts/data/build_foreign_split.py first.")
        model = YOLO(model_name)  # COCO-pretrained weights download automatically
        model.train(data=str(args.data), project=project, name=name, exist_ok=True, **cfg)

    print("\nTraining complete!")
    print(f"Best weights: {project}/{name}/weights/best.pt")
    print(f"Next step: python scripts/eval/evaluate.py --weights {project}/{name}/weights/best.pt")


if __name__ == "__main__":
    main()
