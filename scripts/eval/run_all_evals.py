"""Evaluate every finished run and collect one comparison table.

    python scripts/eval/run_all_evals.py --runs <runs dir> --results <results dir>

For each run with weights/best.pt: evaluate.py (foreign test + U.S. eval, skipped if
summary.json exists), then evaluate_oxford.py. Writes <results>/all_runs.csv.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RUNS = ["baseline", "e2_augmented", "e3_fewshot_100", "e3_fewshot_400"]
LABEL = {"baseline": "E1 Baseline", "e2_augmented": "E2 Augmented",
         "e3_fewshot_100": "E3 Few-shot, 100 U.S.", "e3_fewshot_400": "E3 Few-shot, 400 U.S."}


def weights_for(runs, run):
    w = Path(runs) / run / "weights" / "best.pt"
    if run == "baseline" and not w.exists():
        alt = Path(runs).parent / "baseline_best.pt"
        if alt.exists():
            return alt
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    res = Path(a.results)
    table = []
    for run in (a.only or RUNS):
        w = weights_for(a.runs, run)
        if not w.exists():
            print(f"[skip] {run}: no weights yet")
            continue
        out = res / run
        if a.force or not (out / "summary.json").exists():
            subprocess.check_call([sys.executable, str(ROOT / "scripts/eval/evaluate.py"),
                                   "--weights", str(w), "--out", str(out)])
        if a.force or not (out / "oxford_summary.json").exists():
            subprocess.check_call([sys.executable, str(ROOT / "scripts/eval/evaluate_oxford.py"),
                                   "--weights", str(w), "--out", str(out), "--save_images"])
    for run in RUNS:
        out = res / run
        if not (out / "summary.json").exists():
            continue
        s = json.loads((out / "summary.json").read_text())
        row = {"run": LABEL[run]}
        for name in ("foreign_test", "us_eval"):
            if name in s:
                row[f"{name}_mAP50"] = s[name]["overall"]["mAP50"]
                row[f"{name}_mAP50_95"] = s[name]["overall"]["mAP50_95"]
                pk = next(k for k in s[name] if k.startswith("pothole_at_conf"))
                row[f"{name}_pothole_recall"] = s[name][pk]["recall"]
                row[f"{name}_pothole_gt"] = s[name][pk]["gt"]
        if "foreign_test_mAP50" in row and "us_eval_mAP50" in row:
            row["drop_mAP50"] = row["foreign_test_mAP50"] - row["us_eval_mAP50"]
        if (out / "oxford_summary.json").exists():
            o = json.loads((out / "oxford_summary.json").read_text())["conf_0.25"]
            row["oxford_damage_detected"] = o["damage_detected_rate"]
            row["oxford_pothole_found"] = o["pothole_right_class_rate"]
            row["oxford_false_alarm"] = o["nodamage_false_alarm_rate"]
        table.append(row)
    if table:
        keys = sorted({k for r in table for k in r}, key=lambda k: (k != "run", k))
        with open(res / "all_runs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(table)
        for r in table:
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
        print(f"Wrote {res / 'all_runs.csv'}")


if __name__ == "__main__":
    main()
