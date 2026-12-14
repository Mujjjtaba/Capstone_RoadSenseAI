# Model Evaluation — RoadSense AI

The first two sections use each experiment's reserved test split and the results saved by `ml/evaluate.py` in `runs/<experiment>/test_metrics.json`.

## 1. Overall Test Set Comparison

| Experiment | Test Images | Precision | Recall | F1 Score | mAP@50 | mAP@50-95 | Inference (ms/img) | Model Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_split` | 3,100 | 54.27% | 48.01% | 50.95% | **49.12%** | **25.12%** | 3.10 ms | 6.21 MiB |
| `grouped_split` | 3,031 | 55.11% | 47.51% | 51.03% | **44.96%** | **22.29%** | 3.33 ms | 6.21 MiB |
| `held_out_japan` | 4,926 | 37.44% | 32.97% | 35.06% | **26.12%** | **11.47%** | 3.41 ms | 6.20 MiB |

## 2. Per-Class Test Metrics

### Random-Split Baseline (`runs/random_split/test_metrics.json`)
| Class | Precision | Recall | F1 | AP@50 | AP@50-95 |
|---|---:|---:|---:|---:|---:|
| `D00` (Longitudinal) | 55.79% | 48.47% | 51.88% | 49.65% | 27.29% |
| `D10` (Transverse) | 56.47% | 53.46% | 54.92% | 53.12% | 26.38% |
| `D20` (Alligator) | 56.46% | 58.05% | 57.24% | 60.13% | 32.55% |
| `D40` (Pothole) | 48.34% | 32.08% | 38.56% | 33.59% | 14.28% |

### Similarity-Group-Aware Split (`runs/grouped_split/test_metrics.json`)
| Class | Precision | Recall | F1 | AP@50 | AP@50-95 |
|---|---:|---:|---:|---:|---:|
| `D00` (Longitudinal) | 57.07% | 47.76% | 52.00% | 46.74% | 24.54% |
| `D10` (Transverse) | 53.15% | 50.99% | 52.05% | 42.77% | 20.46% |
| `D20` (Alligator) | 58.59% | 57.96% | 58.28% | 59.03% | 31.05% |
| `D40` (Pothole) | 51.61% | 33.33% | 40.51% | 31.30% | 13.10% |

### Cross-Geographical Held-Out Japan (`runs/held_out_japan/test_metrics.json`)
| Class | Precision | Recall | F1 | AP@50 | AP@50-95 |
|---|---:|---:|---:|---:|---:|
| `D00` (Longitudinal) | 24.41% | 42.98% | 31.13% | 21.12% | 9.05% |
| `D10` (Transverse) | 31.57% | 25.06% | 27.94% | 19.74% | 7.40% |
| `D20` (Alligator) | 47.32% | 57.55% | 51.93% | 52.85% | 25.07% |
| `D40` (Pothole) | 46.45% | 6.28% | 11.07% | 10.78% | 4.37% |

## 3. Research Findings & Interpretation
1. **Random vs Grouped Split:** Under identical hyperparameters, `random_split` achieved **49.12% mAP@50** vs **44.96% mAP@50** on `grouped_split` (**-4.16 pp**). Keeping visually related similarity groups together yields a more conservative evaluation, consistent with the hypothesis that cross-split visual similarity inflates random-split metrics. (Note: the two test sets also differ slightly in exact image composition: 3,100 vs 3,031 images.)
2. **Cross-Geographical Domain Shift (`held_out_japan`):** Evaluating on completely unseen Japan imagery drops overall `mAP@50` to **26.12%**, with `D20` (alligator cracks, 52.85% AP@50) transferring far better than `D40` (potholes, 10.78% AP@50, 6.28% recall).
3. **Class Imbalance Impact:** Across all runs, `D40` (11.7% of objects) has the lowest recall and AP.

## 4. Pothole operating-point experiments

Each row uses the same 3,024 grouped validation images, including 526 labeled potholes. The evaluator uses batches of eight matching image shapes, confidence 0.25, NMS IoU 0.45 and one-to-one matching at IoU 0.50. The last column shows the most matches each method achieved at any validation threshold allowing up to 85 false pothole detections. Those thresholds are selected on validation.

| Method | Potholes found at 0.25 | False pothole detections | Pothole AP50 | Found within 85 false detections |
|---|---:|---:|---:|---:|
| Grouped baseline, 640 px | 156 | 87 | 38.93% | 156 |
| Same weights, 960 px inference | 137 | 107 | 33.85% | 122 |
| Same weights, multi-scale and flipped inference at 640 px | 183 | 140 | 39.18% | 142 |
| Four-epoch country-balanced pilot, 640 px | 184 | 152 | 35.46% | 135 |
| Three-epoch continuation on all grouped training images, 640 px | 171 | 99 | 39.97% | 164 |

The pilot completed four epochs on 2,012 training images. Its three crack AP50 scores also fell, from 50.63%, 55.76%, 63.24% to 48.10%, 52.28%, 60.63% for D00, D10 and D20. Its first epoch recorded a non-finite validation classification loss. Subsequent epochs and the independent checkpoint evaluation produced finite metrics. The multi-scale pass improved all three crack AP50 scores but generated more pothole false detections. These experiments kept the original grouped checkpoint available for inspections.

The reviewed single-image application measurement was 158 matches and 85 false detections at 0.25. The table uses batched, full-precision box coordinates and scores for every method. Use the table's baseline for comparisons with these runs. Of its 370 missed potholes, 246 had a D40 prediction below 0.25 as their highest-overlap neighbor with IoU of at least 0.50. The row-level error export retains these boxes and scores for inspection. Reproduction commands and the error CSV format are in [Model training](MODEL_TRAINING.md).

The full-data continuation gained eight pothole matches within the validation false-detection budget. D00 and D10 AP50 fell from 50.63% and 55.76% to 49.82% and 55.65%. D20 AP50 increased from 63.24% to 63.85%. The frozen thresholds for the grouped test comparison were 0.2570688725 for the baseline and 0.2652082741 for the continuation.

### Reserved grouped test with the validation-selected thresholds

Both checkpoints were scored on the same 3,031 test images containing 576 annotated potholes.

| Checkpoint | Potholes found | False pothole detections | Pothole recall | Pothole precision | Pothole AP50 |
|---|---:|---:|---:|---:|---:|
| Grouped baseline | 156 | 90 | 27.08% | 63.41% | 37.92% |
| Full-data continuation | 166 | 95 | 28.82% | 63.60% | 38.43% |

The continuation found ten additional potholes and produced five additional false detections. Test AP50 improved for D00 and D10. D20 AP50 fell from 60.36% to 59.88%. The original grouped checkpoint remains the website default. The candidate is available locally at `runs/grouped_continuation_v1/weights/best.pt` for explicit selection. These results describe this grouped split. The candidate trained on Japanese scenes and is ineligible for the Japan holdout.
