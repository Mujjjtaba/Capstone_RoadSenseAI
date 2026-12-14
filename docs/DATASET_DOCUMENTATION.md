# Dataset Documentation — RDD2022 & Prepared YOLO Datasets

## 1. Original Source Dataset (RDD2022)
RoadSense AI uses the **Road Damage Dataset 2022 (RDD2022)** released through CRDDC2022.
The original archive remains completely untouched at:
`C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022\RDD2022`

### Original Subset Breakdown (47,420 total image files)

| Country / Subset | Annotated Train Images | Unannotated Test Images |
|---|---:|---:|
| China Drone | 2,401 | — |
| China MotorBike | 1,977 | 500 |
| Czech Republic | 2,829 | 709 |
| India | 7,706 | 1,959 |
| Japan | 10,506 | 2,627 |
| Norway | 8,161 | 2,040 |
| United States | 4,805 | 1,200 |
| **Total** | **38,385** | **9,035** |

> **Important:** The 9,035 original test images have no ground-truth XML annotations and are never used as labelled evaluation data.

## 2. Prepared Datasets
Two separate prepared YOLO datasets exist in `dataset/`, both containing the exact same **30,943 images** and **45,585 target objects** (including **11,724 empty negative images**):

### A. Random-Split Baseline (`dataset/roadsense_yolo`)
- Country-stratified 80% / 10% / 10% split with `random.seed(42)`.
- `train`: 24,752 images (36,197 objects)
- `val`: 3,091 images (4,606 objects)
- `test`: 3,100 images (4,782 objects)

### B. Similarity-Group-Aware Split (`dataset/roadsense_yolo_grouped`)
- Built by keeping all 129 geometric-similarity connected components (325 images) intact within a single split (145 images reassigned via majority vote with tie-break `train > val > test`).
- `train`: 24,888 images (36,423 objects)
- `val`: 3,024 images (4,486 objects)
- `test`: 3,031 images (4,676 objects)

### Final Class Distribution (Both Datasets)

| Class ID | Code | Meaning | Objects | Share |
|---:|---|---|---:|---:|
| 0 | `D00` | Longitudinal crack | 23,416 | 51.4% |
| 1 | `D10` | Transverse crack | 9,648 | 21.2% |
| 2 | `D20` | Alligator crack | 7,202 | 15.8% |
| 3 | `D40` | Pothole | 5,319 | 11.7% |
| **Total** | | | **45,585** | **100.0%** |
