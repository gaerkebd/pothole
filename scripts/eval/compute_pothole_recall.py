"""Pothole (D40) recall and precision at a fixed confidence threshold.

mAP sweeps every threshold; a city crew would run the model at one setting.
This scores the model the way it would be deployed: keep predictions with
confidence >= conf, then greedily match each to an unmatched ground-truth
pothole with IoU >= 0.5.

Usage (standalone):
    python scripts/eval/compute_pothole_recall.py --weights best.pt \
        --images data/processed/images/us_eval --labels data/processed/labels/us_eval
"""

import argparse
from pathlib import Path

import numpy as np

POTHOLE = 3


def _xywhn_to_xyxy(b, w, h):
    cx, cy, bw, bh = b
    return np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def pothole_recall(model, image_dir: Path, label_dir: Path, conf=0.25, iou_thr=0.5,
                   imgsz=640, device=None):
    gt_total = matched = pred_total = 0
    # Pass the folder, not a list of paths: Ultralytics treats a list as ONE batch,
    # which tried to put all 1000 images on the GPU at once (CUDA OOM).
    kw = dict(conf=conf, imgsz=imgsz, verbose=False, stream=True, batch=16)
    if device:
        kw["device"] = device
    for res in model.predict(str(image_dir), **kw):
        h, w = res.orig_shape
        lbl = Path(label_dir) / (Path(res.path).stem + ".txt")
        gts = []
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                parts = line.split()
                if len(parts) == 5 and int(parts[0]) == POTHOLE:
                    gts.append(_xywhn_to_xyxy([float(v) for v in parts[1:]], w, h))
        boxes = res.boxes
        preds = boxes.xyxy[boxes.cls == POTHOLE].cpu().numpy() if len(boxes) else np.zeros((0, 4))
        scores = boxes.conf[boxes.cls == POTHOLE].cpu().numpy() if len(boxes) else np.zeros(0)
        order = np.argsort(-scores)

        used = [False] * len(gts)
        for i in order:
            best, best_j = 0.0, -1
            for j, g in enumerate(gts):
                if not used[j]:
                    v = _iou(preds[i], g)
                    if v > best:
                        best, best_j = v, j
            if best >= iou_thr:
                used[best_j] = True
                matched += 1
        gt_total += len(gts)
        pred_total += len(preds)

    return {
        "conf": conf, "iou": iou_thr, "gt": gt_total, "pred": pred_total, "matched": matched,
        "recall": matched / gt_total if gt_total else 0.0,
        "precision": matched / pred_total if pred_total else 0.0,
    }


if __name__ == "__main__":
    from ultralytics import YOLO
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    print(pothole_recall(YOLO(a.weights), a.images, a.labels, conf=a.conf))
