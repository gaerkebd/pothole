"""Score a model on the team's own Oxford, OH road photos.

The Oxford photos are labeled per image (the folder names the damage type),
not with boxes, so this is an image-level test:
  - right-class hit: the model draws at least one box of the folder's class
  - any-damage hit:  the model draws at least one box of any damage class
  - false alarm:     on a 5_nodamage image, the model draws any box at all
Scored at a deployment confidence (default 0.25) and a lenient one (0.10).

Usage:
    python scripts/eval/evaluate_oxford.py --weights best.pt --out results/baseline
Writes <out>/oxford_per_class.csv, <out>/oxford_summary.json and
<out>/oxford_pred/ (images with boxes drawn, for slides).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.constants import CLASS_NAMES, PROJECT_ROOT

OXFORD = PROJECT_ROOT / "Oxford_damage_sets"
FOLDERS = {"1_longitudinal_crack": 0, "2_transverse_crack": 1, "3_alligator_crack": 2,
           "4_pothole": 3, "5_nodamage": None}
EXTS = {".jpg", ".jpeg", ".png"}


def images(folder):
    return sorted(p for p in (OXFORD / folder).iterdir() if p.suffix.lower() in EXTS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--confs", type=float, nargs="+", default=[0.25, 0.10])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--save_images", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(a.weights))
    low = min(a.confs)

    # One prediction pass at the lowest threshold; higher thresholds filter it.
    preds = {}
    for folder in FOLDERS:
        for img in images(folder):
            kw = dict(conf=low, imgsz=a.imgsz, verbose=False)
            if a.device:
                kw["device"] = a.device
            r = model.predict(str(img), **kw)[0]
            preds[(folder, img.name)] = [(int(c), float(s)) for c, s in
                                         zip(r.boxes.cls.tolist(), r.boxes.conf.tolist())]
            if a.save_images:
                d = a.out / "oxford_pred" / folder
                d.mkdir(parents=True, exist_ok=True)
                r.save(filename=str(d / (img.stem + ".jpg")), conf=True)

    rows, summary = [], {"weights": str(a.weights)}
    for conf in a.confs:
        dmg_n = dmg_hit = 0
        for folder, cls in FOLDERS.items():
            names = [n for (f, n) in preds if f == folder]
            kept = {n: [c for c, s in preds[(folder, n)] if s >= conf] for n in names}
            n = len(names)
            anyhit = sum(1 for v in kept.values() if v)
            row = {"conf": conf, "folder": folder, "images": n, "any_box_rate": anyhit / n if n else None}
            if cls is None:
                row["false_alarm_rate"] = row.pop("any_box_rate")
                row["right_class_rate"] = None
            else:
                right = sum(1 for v in kept.values() if cls in v)
                row["right_class_rate"] = right / n if n else None
                row["false_alarm_rate"] = None
                dmg_n += n
                dmg_hit += anyhit
            rows.append(row)
        summary[f"conf_{conf}"] = {
            "damage_images": dmg_n,
            "damage_detected_rate": dmg_hit / dmg_n if dmg_n else None,
            "pothole_right_class_rate": next(r["right_class_rate"] for r in rows
                                             if r["conf"] == conf and r["folder"] == "4_pothole"),
            "nodamage_false_alarm_rate": next(r["false_alarm_rate"] for r in rows
                                              if r["conf"] == conf and r["folder"] == "5_nodamage"),
        }
    keys = ["conf", "folder", "images", "right_class_rate", "any_box_rate", "false_alarm_rate"]
    with open(a.out / "oxford_per_class.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})
    (a.out / "oxford_summary.json").write_text(json.dumps(summary, indent=2))
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
