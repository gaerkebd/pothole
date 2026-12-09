# Final results (Dec 9, 2026)

All numbers come from `notebooks/08_final_run_colab.ipynb` on a Colab T4. Raw outputs live in
`MyDrive/pothole_final/results/<run>/` (`summary.json`, `metrics_per_class.csv`, `oxford_per_class.csv`)
and the comparison table in `results/all_runs.csv`.

## Setups
- **E1 Baseline:** YOLOv8s, COCO-pretrained, fine-tuned on 8,000 foreign RDD2022 images (Trey's run, 28 of 30 epochs).
- **E2 Augmented:** same as E1 with heavier augmentation (`configs/train/e2_augmented.yaml`), 30 epochs.
- **E3 Few-shot:** E1 fine-tuned 30 epochs on 100 or 400 U.S. images from the 500-image pool, first 10 layers frozen,
  best epoch picked on 100 held-back pool images (`scripts/data/build_fewshot_pool.py`). No `us_eval` image is used.

## Main table
| Setup | Foreign test mAP@50 | U.S. test mAP@50 | U.S. pothole recall @0.25 | Oxford potholes found @0.25 | Oxford false alarms @0.25 |
|---|---|---|---|---|---|
| E1 Baseline | 0.518 | 0.439 | 32% | 18% | 29% |
| E2 Augmented | 0.478 | 0.464 | 30% | 12% | 14% |
| E3 Few-shot, 100 U.S. images | 0.498 | 0.457 | 20% | 12% | 29% |
| E3 Few-shot, 400 U.S. images | 0.390 | 0.479 | 12% | 0% | 29% |

Foreign test = 1,000 held-out foreign images. U.S. test = 4,305 images (129 pothole boxes).
Oxford = 85 team photos labeled per image: 28 longitudinal, 13 transverse, 20 alligator, 17 pothole, 7 no damage.

## Baseline per class (mAP@50, foreign -> U.S.)
Longitudinal 0.519 -> 0.579, transverse 0.495 -> 0.425, alligator 0.641 -> 0.548, pothole 0.418 -> 0.206.

## Findings
1. The overall domain gap is modest (0.518 -> 0.439 mAP@50) but potholes lose half their accuracy.
2. Few-shot U.S. data raises U.S. mAP (0.439 -> 0.479 with 400 images) through cracks, but the pool holds only 6
   potholes, so pothole recall falls (32% -> 12%) and foreign accuracy drops (0.518 -> 0.390).
3. On Oxford phone photos, the baseline finds the right type for 64% of longitudinal-crack photos but 18% of pothole
   photos at confidence 0.25 (53% at 0.10). Transverse cracks are almost never found.

## Reproduce
Open `notebooks/08_final_run_colab.ipynb` in Colab (T4) and Run all. It needs `pothole_final/rdd2022_raw.tar`,
`pothole_final/baseline_best.pt` and `pothole_final/claude_code.zip` in My Drive.
