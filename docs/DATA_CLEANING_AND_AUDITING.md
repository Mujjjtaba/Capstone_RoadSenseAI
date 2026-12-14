# Data Cleaning and Auditing

## 1. Image & Annotation Integrity Audit
- All **38,385** original training images and **38,385** Pascal VOC XML files were paired and parsed.
- **0** missing images, **0** missing XMLs, **0** invalid XML files.
- **65,712** total annotated objects across 12 label strings (`D00`, `D10`, `D20`, `D40`, `D43`, `D44`, `D50`, `Repair`, `D01`, `D11`, `Block crack`, `D0w0`).

## 2. Bounding-Box Coordinate Audit
Checked every bounding box against image width $W$ and height $H$:
- $0 \le x_{\min} < x_{\max} \le W$
- $0 \le y_{\min} < y_{\max} \le H$

One invalid zero-width box was found:
- **Image:** `Japan_001265.jpg` (`D20`, `xmin=198, ymin=474, xmax=198, ymax=475`)
- **Decision:** Excluded the entire image conservatively rather than inventing coordinates. Visual evidence preserved at `dataset_audit/reports/Japan_001265_overlay.jpg`.

## 3. Four-Class Filtering Policy
Original 38,385 images fell into four categories:

| Category | Images | Action |
|---|---:|---|
| Target-only (`D00, D10, D20, D40` only) | 19,221 | **Kept** |
| Empty annotations (no objects) | 11,724 | **Kept** (negative samples) |
| Mixed target + non-target | 4,546 | **Excluded** |
| Other-only (non-target labels only) | 2,894 | **Excluded** |
| **Total** | **38,385** | |

**Rationale for excluding mixed images:** Simply deleting unselected labels (such as `D44` or `Repair`) would teach the detector that visible unmodelled damage is background. Excluding mixed images preserves clean supervision for the 4-class controlled study.

### Reviewing excluded pothole scenes

To regenerate the initial conversion in a new location, run `python scripts/build_yolo_dataset.py --source "D:/RDD2022" --output "dataset/roadsense_new"` against extracted country folders. Add `--audit-only` to write `eligible_images.csv` and `excluded_images.csv` without copying the photographs. The converter records mixed labels, non-target-only annotations, malformed XML, image or dimension failures, and invalid target boxes. Empty annotations remain eligible negative examples. These counts precede duplicate quarantine and similarity grouping.

A fresh source audit accounted for all 38,385 annotated images. It found 30,944 eligible images and 7,441 exclusions (4,546 mixed, 2,894 non-target-only and one invalid box). All six manifest fields, including original split and object count, matched for every one of the 30,943 historical prepared images. The extra eligible image was the US duplicate subsequently quarantined.

The original XML contains 796 mixed-label scenes with 1,225 pothole boxes. Of these boxes, 858 come from Japan, 231 from India, 128 from China MotorBike and 8 from China Drone. Build the local review set from the original country ZIPs. Substitute their directory for the example path.

```powershell
python -m scripts.review_mixed_potholes --archives "D:/RDD2022"
```

Open `dataset/mixed_pothole_review_v1/review.csv` and its corresponding previews. Red outlines mark potholes, cyan marks the three target crack classes and yellow marks other source labels. The CSV identifies the original XML and full-resolution image in each archive. Record corrections and decisions there. Before adding an accepted scene to a training version, check all four target annotations against the original and check its scene group against reserved validation and test images. Japanese scenes are ineligible for training any Japan-holdout model.

## 4. Exact Duplicate Quarantine
One pixel-identical image pair was detected (`United_States_United_States_001623.jpg` and `United_States_United_States_003917.jpg`) with slightly differing annotations. After visual review, `001623` was retained and `003917` (plus its label) was moved to `dataset/roadsense_yolo/audit_quarantine/`, leaving **30,943** images and **45,585** objects.

## 5. Final Grouped-Dataset Audit
`scripts/final_grouped_dataset_audit.py` independently verified:
- 30,943 images and 30,943 matching `.txt` labels (11,724 empty negative files)
- 45,585 valid bounding boxes matching `dataset_manifest.csv`
- **0 errors** (`PASS: GROUPED DATASET INTEGRITY VERIFIED`)
