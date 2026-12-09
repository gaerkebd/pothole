"""E2: train YOLOv8s on the foreign split with heavier augmentation.

Same entry point as the baseline so the two runs differ only in augmentation:
    python scripts/train/train_e2_augmented.py --project <runs dir>
    python scripts/train/train_e2_augmented.py --project <runs dir> --resume
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
cmd = [sys.executable, str(ROOT / "scripts/train/train_baseline.py"),
       "--config", str(ROOT / "configs/train/e2_augmented.yaml"), "--name", "e2_augmented"] + sys.argv[1:]
sys.exit(subprocess.call(cmd))
