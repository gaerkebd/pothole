"""Evaluate trained weights on the foreign test split and the U.S. holdout.

Usage:
    python scripts/eval/evaluate.py --weights runs/baseline/weights/best.pt
    python scripts/eval/evaluate.py --weights /content/drive/MyDrive/pothole_runs/baseline/weights/best.pt \
        --out /content/drive/MyDrive/pothole_results/baseline

For each eval set it reports, per class and overall:
  - mAP@0.5 and mAP@0.5:0.95 (Ultralytics validator, conf=0.001)
  - precision / recall / F1 at the confidence Ultralytics picks to maximise mean F1
  - pothole (D40) recall and precision at a fixed deployment threshold
    (default conf 0.25, IoU 0.5), computed in compute_pothole_recall.py

Writes <out>/metrics_per_class.csv, <out>/summary.json and prints a table.
The domain gap is the drop from foreign_test to us_eval.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.constants import CLASS_NAMES, DATA_PROCESSED, PROJECT_ROOT
from compute_pothole_recall import pothole_recall

EVAL_SETS = {
    # name: (data yaml, split key inside the yaml, image folder for the pothole check)
    "foreign_test": (PROJECT_ROOT / "configs/data/rdd_baseline.yaml", "test", "test"),
    "us_eval": (PROJECT_ROOT / "configs/data/rdd_us_eval.yaml", "val", "us_eval"),
}


def f1(p, r):
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def evaluate_set(model, name, data_yaml, split, imgsz, batch, device):
    kw = dict(data=str(data_yaml), split=split, imgsz=imgsz, batch=batch, conf=0.001,
              iou=0.6, plots=True, verbose=False, project=str(OUT / "val_plots"), name=name,
              exist_ok=True)
    if device:
        kw["device"] = device
    m = model.val(**kw)
    box = m.box
    rows = []
    for i, cls_id in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        rows.append({"eval_set": name, "class": CLASS_NAMES[int(cls_id)],
                     "precision": p, "recall": r, "f1": f1(p, r), "mAP50": ap50, "mAP50_95": ap})
    present = {int(c) for c in box.ap_class_index}
    for c, cname in enumerate(CLASS_NAMES):
        if c not in present:  # class has no ground-truth boxes in this set
            rows.append({"eval_set": name, "class": cname, "precision": None, "recall": None,
                         "f1": None, "mAP50": None, "mAP50_95": None})
    overall = {"eval_set": name, "class": "all", "precision": box.mp, "recall": box.mr,
               "f1": f1(box.mp, box.mr), "mAP50": box.map50, "mAP50_95": box.map}
    return [overall] + rows


def main():
    global OUT
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None,
                   help="Output folder (default: results/<run name>)")
    p.add_argument("--sets", nargs="+", default=list(EVAL_SETS), choices=list(EVAL_SETS))
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--pothole_conf", type=float, default=0.25)
    args = p.parse_args()

    run_name = args.weights.parent.parent.name
    OUT = (args.out or PROJECT_ROOT / "results" / run_name).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights))

    all_rows, summary = [], {"weights": str(args.weights)}
    for name in args.sets:
        data_yaml, split, folder = EVAL_SETS[name]
        if not data_yaml.exists():
            print(f"[skip] {name}: {data_yaml} missing")
            continue
        print(f"\n=== {name} ===")
        rows = evaluate_set(model, name, data_yaml, split, args.imgsz, args.batch, args.device)
        pr = pothole_recall(model, DATA_PROCESSED / "images" / folder,
                            DATA_PROCESSED / "labels" / folder, conf=args.pothole_conf,
                            imgsz=args.imgsz, device=args.device)
        all_rows += rows
        summary[name] = {"overall": rows[0], f"pothole_at_conf_{args.pothole_conf}": pr}

    with open(OUT / "metrics_per_class.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    fmt = lambda v: "   -  " if v is None else f"{v:6.3f}"
    print(f"\n{'set':14s}{'class':26s}{'P':>7s}{'R':>7s}{'F1':>7s}{'mAP50':>7s}{'mAP50-95':>9s}")
    for r in all_rows:
        print(f"{r['eval_set']:14s}{r['class']:26s}{fmt(r['precision'])} {fmt(r['recall'])}"
              f"{fmt(r['f1'])} {fmt(r['mAP50'])}  {fmt(r['mAP50_95'])}")
    for name in args.sets:
        if name in summary:
            pr = summary[name][f"pothole_at_conf_{args.pothole_conf}"]
            print(f"{name}: pothole recall @conf {args.pothole_conf} = {pr['recall']:.3f} "
                  f"({pr['matched']}/{pr['gt']}), precision = {pr['precision']:.3f}")
    if "foreign_test" in summary and "us_eval" in summary:
        a, b = summary["foreign_test"]["overall"]["mAP50"], summary["us_eval"]["overall"]["mAP50"]
        print(f"\nDomain gap (mAP@0.5): foreign {a:.3f} -> U.S. {b:.3f}  (drop {a - b:+.3f})")
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
