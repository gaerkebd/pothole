"""E3: fine-tune the E1 baseline on N labeled U.S. images (N = 100 or 400).

    python scripts/train/train_e3_fewshot.py --n 100 --baseline <runs>/baseline/weights/best.pt --project <runs dir>

Run scripts/data/build_fewshot_pool.py first.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
p = argparse.ArgumentParser()
p.add_argument("--n", type=int, choices=[100, 400], required=True)
p.add_argument("--baseline", required=True, help="E1 best.pt to start from")
p.add_argument("--project", required=True)
p.add_argument("--resume", action="store_true")
a = p.parse_args()
cmd = [sys.executable, str(ROOT / "scripts/train/train_baseline.py"),
       "--config", str(ROOT / f"configs/train/e3_fewshot_{a.n}.yaml"),
       "--data", str(ROOT / f"configs/data/rdd_e3_{a.n}.yaml"),
       "--model", a.baseline, "--name", f"e3_fewshot_{a.n}", "--project", a.project]
if a.resume:
    cmd.append("--resume")
sys.exit(subprocess.call(cmd))
