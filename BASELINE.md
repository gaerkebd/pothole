# Baseline pipeline

Easiest path: open `notebooks/00_baseline_colab.ipynb` in Colab (T4 GPU) and run the cells top to bottom.

Same steps from a terminal:

```bash
pip install -r requirements.txt
python scripts/data/download_rdd2022.py --skip_norway          # FigShare, ~13 GB zip; only kept countries are extracted
python scripts/data/voc_to_yolo.py                             # VOC XML -> YOLO labels + data/processed/index.csv
python scripts/data/build_foreign_split.py --n_total 10000     # foreign train/val/test (80/10/10)
python scripts/data/build_us_eval.py --fewshot_pool 500        # U.S. eval set + E3 few-shot pool
python scripts/data/verify_dataset.py                          # checks + class counts
python scripts/train/train_baseline.py --config configs/train/baseline_fast.yaml --project <runs dir>
python scripts/eval/evaluate.py --weights <runs dir>/baseline/weights/best.pt
```

If training is interrupted, rerun the train command with `--resume`.

## What gets produced

| File | Use |
|---|---|
| `configs/data/rdd_baseline.yaml` | foreign train/val/test |
| `configs/data/rdd_us_eval.yaml` | U.S. holdout, used only for evaluation |
| `data/processed/split_manifest_*.csv` | which image went into which split |
| `data/processed/dataset_summary.json` | image and box counts per split (Data section of the report) |
| `results/<run>/metrics_per_class.csv` | P, R, F1, mAP@0.5, mAP@0.5:0.95 per class, foreign test vs U.S. |
| `results/<run>/summary.json` | overall numbers + pothole recall/precision at conf 0.25 |
| `results/<run>/val_plots/` | PR curves, confusion matrices, example predictions |

## Choices worth knowing

- **Classes:** D00, D10, D20, D40 only. Other RDD2022 labels (D43, D44, repair, ...) are dropped; an image whose boxes are all dropped becomes a clean-road image.
- **Excluded:** China_Drone (overhead view). Norway is optional because of its size.
- **Splits are seeded (42) and sorted first**, so every teammate and every rerun gets identical splits.
- **The U.S. few-shot pool is carved out now**, so the baseline, E2 and E3 are all scored on the same U.S. images.
- **Two kinds of P/R:** `metrics_per_class.csv` uses Ultralytics' threshold that maximizes F1. Pothole recall in `summary.json` uses a fixed conf of 0.25, which is how the model would actually be run.
- `baseline.yaml` (YOLOv8m, 50 epochs) is the plan from the proposal. `baseline_fast.yaml` (YOLOv8s, 30 epochs) is for a tight deadline. Report whichever one you ran.
