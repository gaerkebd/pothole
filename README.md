# Pothole and Crack Detection: Foreign Roads to U.S. Roads

CSE 433/533 Deep Learning final project (Section B, Dr. Li), Miami University, Fall 2026
Team: Max Baumstark, Trey Maenle, Braden Gaerke, Ryan Kerchenski

We train a YOLOv8s detector on road-damage photos from Japan, India, the Czech Republic and China (RDD2022) and test how well it transfers to U.S. roads. We use two U.S. test sets: the RDD2022 United States images and 85 photos we took ourselves in Oxford, Ohio. The model detects four classes: D00 longitudinal crack, D10 transverse crack, D20 alligator crack and D40 pothole.

The final code is on the `baseline-pipeline` branch.

## Results

| Model | What changed | Foreign mAP@0.5 | U.S. mAP@0.5 | U.S. pothole recall | Oxford potholes found | Oxford false alarms |
|---|---|---|---|---|---|---|
| E1 baseline | YOLOv8s, default augmentation | 0.518 | 0.439 | 32% | 18% | 29% |
| E2 augmented | heavier color, geometry and mixup augmentation | 0.478 | 0.464 | 30% | 12% | 14% |
| E3-100 | E1 fine-tuned on 100 U.S. images | 0.498 | 0.457 | 20% | 12% | 29% |
| E3-400 | E1 fine-tuned on 400 U.S. images | 0.390 | 0.479 | 12% | 0% | 29% |

Full numbers are in `RESULTS.md` and `results/all_runs.csv`, and charts are in `results/*.png`. Pothole recall is computed at confidence 0.25 and IoU 0.5. The Oxford columns are image-level scores at confidence 0.25.

## Trained weights

The weights are too large for GitHub, so they are in Google Drive:

https://drive.google.com/drive/folders/1ciHicVeIez91x5tHf5NZ8bSDdu5sVKRZ?usp=drive_link

| File in Drive | Model |
|---|---|
| `baseline_best.pt` | E1 baseline |
| `runs/e2_augmented/weights/best.pt` | E2 augmented |
| `runs/e3_fewshot_100/weights/best.pt` | E3-100 |
| `runs/e3_fewshot_400/weights/best.pt` | E3-400 |

## Option 1: run a trained model on a photo (about 5 minutes)

This option needs only the weights, not the dataset. Run the following in Google Colab or any Python 3.10+ environment:

```bash
pip install ultralytics
```

```python
from ultralytics import YOLO
model = YOLO("baseline_best.pt")            # or any best.pt from the table above
r = model.predict("your_photo.jpg", conf=0.25)[0]
r.save("prediction.jpg")                    # image with boxes, labels and confidence scores
```

The number next to each label is the model's confidence, from 0 to 1. Lower `conf` to 0.10 to see more detections, which also brings more false alarms.

## Option 2: reproduce the Oxford results (about 10 minutes)

The Oxford photos are in the repo under `Oxford_damage_sets/`, sorted into one folder per damage type, with `index.csv` as the label file. Download the weights, then run:

```bash
pip install -r requirements.txt
python scripts/eval/evaluate_oxford.py --weights baseline_best.pt --out results/baseline --save_images
```

The script writes `oxford_per_class.csv` and `oxford_summary.json` to the folder given with `--out`. With `--save_images`, it also writes `oxford_pred/`, which holds every photo with its predicted boxes drawn on. Swap in another `best.pt` to score the other models.

## Option 3: full pipeline from scratch (several hours on a GPU)

The easiest path is to open `notebooks/08_final_run_colab.ipynb` in Colab with a T4 GPU and run the cells top to bottom. It mounts Google Drive, builds the data, trains E2 and E3, and runs every evaluation. `notebooks/00_baseline_colab.ipynb` does the same for the E1 baseline.

The same steps from a terminal:

```bash
pip install -r requirements.txt

# Data (about 13 GB download from FigShare)
python scripts/data/download_rdd2022.py --skip_norway
python scripts/data/voc_to_yolo.py
python scripts/data/build_foreign_split.py --n_total 10000   # 8,000 / 1,000 / 1,000 foreign split
python scripts/data/build_us_eval.py --fewshot_pool 500      # 4,305 U.S. eval images + 500-image pool
python scripts/data/build_fewshot_pool.py                    # E3 splits: 100 val, 400 train, 100 train subset
python scripts/data/verify_dataset.py

# Training (30 epochs each, about 1 to 2 hours per run on a T4)
python scripts/train/train_baseline.py --config configs/train/baseline_fast.yaml --project runs
python scripts/train/train_e2_augmented.py --project runs
python scripts/train/train_e3_fewshot.py --n 100 --baseline runs/baseline/weights/best.pt --project runs
python scripts/train/train_e3_fewshot.py --n 400 --baseline runs/baseline/weights/best.pt --project runs

# Evaluation and figures
python scripts/eval/run_all_evals.py --runs runs --results results
python scripts/analysis/plot_metrics.py --results results
```

Add `--resume` to any training command to continue an interrupted run. Every split uses seed 42, so the data splits are reproducible.

## Repository layout

| Path | Contents |
|---|---|
| `configs/data/` | dataset YAMLs: foreign split, U.S. eval, E3 few-shot sets, Oxford |
| `configs/train/` | hyperparameters for E1, E2 and E3 |
| `scripts/data/` | download, VOC-to-YOLO conversion and split building |
| `scripts/train/` | training entry points (E2 and E3 wrap `train_baseline.py`) |
| `scripts/eval/` | mAP and pothole-recall evaluation, Oxford scoring, and the run-everything script |
| `scripts/analysis/` | charts, tables and prediction images |
| `src/` | shared constants and conversion helpers |
| `notebooks/` | Colab notebooks for each stage |
| `Oxford_damage_sets/` | our 85 labeled Oxford, OH photos |
| `results/` | final metrics CSVs and charts |
| `BASELINE.md`, `RESULTS.md` | baseline pipeline notes and the full results write-up |

## Training settings

YOLOv8s pretrained on COCO, 640 px input, AdamW (lr0 0.001, lrf 0.01), batch 16, 30 epochs, patience 10 and seed 42. E2 adds hsv_h 0.03, hsv_s 0.8, hsv_v 0.6, rotation up to 5 degrees, translate 0.2, scale 0.7, shear 2, perspective 0.0005 and mixup 0.15. E3 starts from E1's weights, freezes the first 10 layers, and uses lr0 0.0005, lrf 0.1, warmup 1 and close_mosaic 5.
