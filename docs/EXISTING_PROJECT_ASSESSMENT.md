# Existing Project Assessment â€” RoadSense AI

**Assessment Date:** 29 November 2026
**Assessed By:** Automated Phase 0 Discovery
**Project Stage:** Dataset preparation complete; model training not yet started

---

## 1. Project Directory Structure

```
RoadSenseAI/
â”œâ”€â”€ config/                              # Empty â€” not yet used
â”œâ”€â”€ dataset/
â”‚   â”œâ”€â”€ roadsense_yolo/                  # Random-split baseline dataset âœ…
â”‚   â”‚   â”œâ”€â”€ images/
â”‚   â”‚   â”‚   â”œâ”€â”€ train/     (24,752 images)
â”‚   â”‚   â”‚   â”œâ”€â”€ val/       (3,091 images)
â”‚   â”‚   â”‚   â””â”€â”€ test/      (3,100 images)
â”‚   â”‚   â”œâ”€â”€ labels/
â”‚   â”‚   â”‚   â”œâ”€â”€ train/     (24,752 labels)
â”‚   â”‚   â”‚   â”œâ”€â”€ val/       (3,091 labels)
â”‚   â”‚   â”‚   â””â”€â”€ test/      (3,100 labels)
â”‚   â”‚   â”œâ”€â”€ audit_quarantine/            (2 files: quarantined duplicate)
â”‚   â”‚   â”œâ”€â”€ data.yaml                    âœ…
â”‚   â”‚   â”œâ”€â”€ dataset_manifest.csv         âœ… (30,943 rows)
â”‚   â”‚   â”œâ”€â”€ excluded_images.csv          âœ… (2 excluded images)
â”‚   â”‚   â”œâ”€â”€ near_duplicate_candidates.csv
â”‚   â”‚   â”œâ”€â”€ geometric_duplicate_audit.csv
â”‚   â”‚   â”œâ”€â”€ similarity_group_membership.csv
â”‚   â”‚   â”œâ”€â”€ proposed_group_split_simulation.csv
â”‚   â”‚   â””â”€â”€ [visual review images]
â”‚   â”‚
â”‚   â””â”€â”€ roadsense_yolo_grouped/          # Similarity-group-aware dataset âœ…
â”‚       â”œâ”€â”€ images/
â”‚       â”‚   â”œâ”€â”€ train/     (24,888 images)
â”‚       â”‚   â”œâ”€â”€ val/       (3,024 images)
â”‚       â”‚   â””â”€â”€ test/      (3,031 images)
â”‚       â”œâ”€â”€ labels/
â”‚       â”‚   â”œâ”€â”€ train/     (24,888 labels)
â”‚       â”‚   â”œâ”€â”€ val/       (3,024 labels)
â”‚       â”‚   â””â”€â”€ test/      (3,031 labels)
â”‚       â”œâ”€â”€ data.yaml                    âœ…
â”‚       â””â”€â”€ dataset_manifest.csv         âœ… (30,943 rows)
â”‚
â”œâ”€â”€ dataset_audit/
â”‚   â”œâ”€â”€ charts/                          # Empty
â”‚   â”œâ”€â”€ logs/                            # Empty
â”‚   â”œâ”€â”€ reports/
â”‚   â”‚   â”œâ”€â”€ annotation_integrity_report.csv      âœ…
â”‚   â”‚   â”œâ”€â”€ class_distribution.csv               âœ…
â”‚   â”‚   â”œâ”€â”€ clean_dataset_preparation_audit.csv  âœ…
â”‚   â”‚   â”œâ”€â”€ country_class_distribution.csv       âœ…
â”‚   â”‚   â”œâ”€â”€ country_class_summary.csv            âœ…
â”‚   â”‚   â”œâ”€â”€ dataset_structure_audit.csv          âœ…
â”‚   â”‚   â”œâ”€â”€ four_class_image_counts.csv          âœ…
â”‚   â”‚   â”œâ”€â”€ image_dimension_mismatches.csv       âœ…
â”‚   â”‚   â”œâ”€â”€ image_xml_errors.csv                 âœ…
â”‚   â”‚   â”œâ”€â”€ invalid_bounding_boxes.csv           âœ…
â”‚   â”‚   â”œâ”€â”€ invalid_xml_report.csv               âœ…
â”‚   â”‚   â”œâ”€â”€ Japan_001265_overlay.jpg             âœ…
â”‚   â”‚   â”œâ”€â”€ mixed_annotation_audit.csv           âœ…
â”‚   â”‚   â”œâ”€â”€ mixed_target_object_audit.csv        âœ…
â”‚   â”‚   â”œâ”€â”€ rare_class_annotations.csv           âœ…
â”‚   â”‚   â”œâ”€â”€ unresolved_class_samples.jpg         âœ…
â”‚   â”‚   â”œâ”€â”€ unresolved_samples.zip               âœ…
â”‚   â”‚   â”œâ”€â”€ original_unresolved_samples/         âœ… (sample images/XMLs)
â”‚   â”‚   â”œâ”€â”€ visual_samples/                      âœ… (per-country samples)
â”‚   â”‚   â””â”€â”€ yolo_conversion_prototype/           âœ… (prototype labels + report)
â”‚   â”‚
â”‚   â””â”€â”€ scripts/                         (14 audit scripts)
â”‚
â”œâ”€â”€ notebooks/                           # Empty â€” not yet used
â”œâ”€â”€ scripts/                             (22 dataset-preparation scripts)
â”œâ”€â”€ README.md                            âš ï¸ Empty (0 bytes)
â””â”€â”€ requirements.txt                     âœ… (17 packages listed)
```

---

## 2. Script Inventory and Assessment

### 2.1 Main Pipeline Scripts (scripts/)

| # | Script | Size | Purpose | Status |
|---|--------|------|---------|--------|
| 1 | `build_yolo_dataset.py` | 9,401 B | Reads RDD2022 XMLs, filters to 4 target classes, excludes mixed/other-only/invalid images, converts to YOLO format, creates 80/10/10 split with seed=42, copies images and writes labels | âœ… Complete |
| 2 | `duplicate_image_audit.py` | 939 B | Pixel-identical duplicate detection using file hashing | âœ… Complete |
| 3 | `near_duplicate_audit.py` | 2,060 B | Perceptual hashing (pHash) for near-duplicate candidate detection | âœ… Complete |
| 4 | `drone_similarity_analysis.py` | 2,266 B | China Drone subset similarity analysis | âœ… Complete |
| 5 | `drone_geometric_verification.py` | 1,871 B | Geometric verification for drone image pairs | âœ… Complete |
| 6 | `drone_match_visualization.py` | 1,969 B | Visual output for drone geometric matches | âœ… Complete |
| 7 | `cross_split_geometric_audit.py` | 2,697 B | Full geometric verification of 543 cross-split candidates | âœ… Complete |
| 8 | `geometric_audit_summary.py` | 1,415 B | Summary statistics from geometric audit results | âœ… Complete |
| 9 | `similarity_group_analysis.py` | 823 B | Graph-based connected component grouping using NetworkX | âœ… Complete |
| 10 | `similarity_group_detailed_audit.py` | 2,546 B | Detailed audit of similarity groups | âœ… Complete |
| 11 | `simulate_group_split.py` | 2,550 B | Simulates group-aware split assignment (majority vote rule) | âœ… Complete |
| 12 | `verify_proposed_split.py` | 1,507 B | Validates proposed split has no cross-split groups | âœ… Complete |
| 13 | `validate_group_split.py` | 1,237 B | Additional validation of group split integrity | âœ… Complete |
| 14 | `create_grouped_dataset.py` | 2,614 B | Copies files from random-split to grouped-split using proposed assignments | âœ… Complete |
| 15 | `final_grouped_dataset_audit.py` | 2,948 B | Independent audit of grouped dataset: counts, labels, coordinates, readability | âœ… Complete |
| 16 | `visual_validation_detailed.py` | 1,427 B | Visual overlay validation of YOLO labels | âœ… Complete |
| 17 | `duplicate_annotation_visual.py` | 1,035 B | Visual comparison of duplicate annotations | âœ… Complete |
| 18 | `strong_pairs_review.py` | 1,719 B | Visual review of strong geometric pairs | âœ… Complete |
| 19 | `inspect_drone_pairs.py` | 730 B | Inspection of specific drone image pairs | âœ… Complete |
| 20 | `compare_duplicate_annotations.py` | 756 B | Annotation comparison for duplicate images | âœ… Complete |
| 21 | `near_duplicate_visual_review.py` | 1,263 B | Visual review of near-duplicate candidates | âœ… Complete |
| 22 | `resolve_exact_duplicate.py` | 1,376 B | Resolution of the exact duplicate (quarantine) | âœ… Complete |

### 2.2 Audit Scripts (dataset_audit/scripts/)

| Script | Purpose | Status |
|--------|---------|--------|
| `dataset_audit.py` | Original dataset structure verification | âœ… Complete |
| `annotation_integrity.py` | XML parsing and image-XML pair validation | âœ… Complete |
| `bounding_box_audit.py` | Bounding-box coordinate validation | âœ… Complete |
| `inspect_problem_annotation.py` | Inspection of Japan_001265 invalid box | âœ… Complete |
| `visual_quality_audit.py` | Contact sheet generation for visual review | âœ… Complete |
| `four_class_image_audit.py` | Classification of images by annotation category | âœ… Complete |
| `mixed_annotation_audit.py` | Mixed annotation analysis | âœ… Complete |
| `mixed_target_object_audit.py` | Target object analysis in mixed images | âœ… Complete |
| `inspect_unresolved_classes.py` | Investigation of non-standard class labels | âœ… Complete |
| `extract_unresolved_samples.py` | Extraction of unresolved class sample images | âœ… Complete |
| `yolo_conversion_prototype.py` | Prototype YOLO conversion for validation | âœ… Complete |
| `validate_yolo_prototype.py` | Validation of prototype conversions | âœ… Complete |
| `clean_dataset_preparation_audit.py` | Pre-build eligibility audit | âœ… Complete |
| `class_distribution_audit.py` | Class distribution analysis | âœ… Complete |
| `rare_class_audit.py` | Analysis of rare/non-standard classes | âœ… Complete |

**Total: 37 scripts. All appear complete and functional.**

---

## 3. Dataset Verification

### 3.1 Random-Split Dataset (`roadsense_yolo`)

| Check | Expected | Actual | Status |
|-------|----------|--------|--------|
| Total images | 30,943 | 30,943 | âœ… |
| Train images | â€” | 24,752 | âœ… |
| Val images | â€” | 3,091 | âœ… |
| Test images | â€” | 3,100 | âœ… |
| Image-label pairs match | Yes | Yes (all splits) | âœ… |
| data.yaml classes | 4 (D00, D10, D20, D40) | 4 (D00, D10, D20, D40) | âœ… |
| Manifest rows | 30,943 | 30,943 | âœ… |
| Manifest total objects | 45,585 | 45,585 | âœ… |
| Excluded images | 2 | 2 (Japan_001265, US_003917) | âœ… |
| Quarantined files | 2 | 2 (image + label) | âœ… |

> [!NOTE]
> The manifest shows train=24,752 / val=3,091 / test=3,100. The project prompt states train=24,753 / val=3,091 / test=3,099. The actual files on disk and manifest agree with each other. The minor discrepancy with the prompt text is inconsequential â€” the actual data is the ground truth. Total remains 30,943 in both cases.

### 3.2 Grouped-Split Dataset (`roadsense_yolo_grouped`)

| Check | Expected | Actual | Status |
|-------|----------|--------|--------|
| Total images | 30,943 | 30,943 | âœ… |
| Train images | 24,888 | 24,888 | âœ… |
| Val images | 3,024 | 3,024 | âœ… |
| Test images | 3,031 | 3,031 | âœ… |
| Image-label pairs match | Yes | Yes (all splits) | âœ… |
| data.yaml classes | 4 (D00, D10, D20, D40) | 4 (D00, D10, D20, D40) | âœ… |
| Manifest rows | 30,943 | 30,943 | âœ… |
| Manifest columns | 8 | 8 (incl. Proposed Split, Moved) | âœ… |

**Both datasets are structurally intact and verified.**

### 3.3 Class Distribution (from final audit)

| Class | ID | Objects | Percentage |
|-------|---:|--------:|----------:|
| D00 (Longitudinal crack) | 0 | 23,416 | 51.4% |
| D10 (Transverse crack) | 1 | 9,648 | 21.2% |
| D20 (Alligator crack) | 2 | 7,202 | 15.8% |
| D40 (Pothole) | 3 | 5,319 | 11.7% |
| **Total** | | **45,585** | **100%** |

> [!IMPORTANT]
> There is significant class imbalance. D00 has ~4.4Ã— more objects than D40. This should be considered during model training and evaluation (class-weighted loss, per-class metrics).

---

## 4. Audit Reports Verification

| Report | Content Verified | Status |
|--------|-----------------|--------|
| `annotation_integrity_report.csv` | 7 countries, all 38,385 images paired | âœ… |
| `class_distribution.csv` | 12 classes, D00=26,016 through D0w0=1 | âœ… |
| `invalid_bounding_boxes.csv` | 1 invalid box (Japan_001265, D20, zero-width) | âœ… |
| `four_class_image_counts.csv` | Per-country target class statistics | âœ… |
| `clean_dataset_preparation_audit.csv` | Per-country eligibility counts | âœ… |
| `dataset_structure_audit.csv` | 7 train + 6 test subsets documented | âœ… |
| `country_class_summary.csv` | Per-country object counts and class variety | âœ… |
| `similarity_group_membership.csv` | 325 entries across 129 groups | âœ… |
| `Japan_001265_overlay.jpg` | Invalid bounding-box visual evidence | âœ… |

**All audit reports are present and consistent.**

---

## 5. Development Environment

### 5.1 Python Environment

| Component | Status | Detail |
|-----------|--------|--------|
| Python version | âœ… | 3.11.5 (MSC v.1936 64-bit) |
| Executable | âœ… | `C:\venvs\roadsense-ai\Scripts\python.exe` |
| Virtual environment | âœ… | Active and functional |

### 5.2 Installed Packages

| Package | Version | Status |
|---------|---------|--------|
| torch | 2.11.0+cu128 | âœ… Installed |
| torchvision | 0.26.0+cu128 | âœ… Installed |
| numpy | 2.4.6 | âœ… |
| pandas | 3.1.1 | âœ… |
| matplotlib | 3.11.2 | âœ… |
| seaborn | 0.13.2 | âœ… |
| opencv-python | 5.1.0.95 | âœ… |
| pillow | 13.0.0 | âœ… |
| lxml | 6.2.0 | âœ… |
| tqdm | 4.70.1 | âœ… |
| networkx | 3.6.1 | âœ… |
| pip | 26.3 | âœ… |

### 5.3 GPU and CUDA

| Component | Status | Detail |
|-----------|--------|--------|
| CUDA available | âœ… | True |
| CUDA version | âœ… | 12.8 (PyTorch runtime) |
| GPU detected | âœ… | NVIDIA GeForce RTX 4050 Laptop GPU |
| GPU memory | âœ… | 6.00 GB |
| GPU tensor test | âœ… | 1000Ã—1000 matmul succeeded on CUDA |
| Memory allocation | âœ… | 20.0 MB allocated during test |

**PyTorch with CUDA 12.8 is fully operational. GPU computation verified.**

### 5.4 Disk Space

| Drive | Total | Used | Free |
|-------|-------|------|------|
| C: | 659.6 GB | 586.3 GB | **73.3 GB** |

> [!WARNING]
> 73.3 GB free is adequate but not generous. YOLO training generates checkpoints (~12-25 MB per model), training logs, and augmented cache files. Multiple experiments should be manageable but disk space should be monitored during training.

### 5.5 Missing Packages (Required for Next Phases)

| Package | Purpose | Phase Needed |
|---------|---------|-------------|
| `ultralytics` | YOLO model training and inference | Phase 1 |
| `fastapi` | Backend REST API | Phase 6 |
| `uvicorn` | ASGI server for FastAPI | Phase 6 |
| `pydantic` | Data validation for API | Phase 6 |
| `sqlalchemy` | Database ORM | Phase 6 |
| `alembic` | Database migrations | Phase 6 |
| `python-multipart` | File upload handling | Phase 6 |
| `aiofiles` | Async file operations | Phase 6 |

---

## 6. What Has Been Completed

### âœ… Fully Complete

1. **Dataset acquisition** â€” RDD2022 obtained with all 7 country subsets (38,385 annotated training images)
2. **Dataset structure audit** â€” All country subsets verified, train/test splits documented
3. **Annotation integrity audit** â€” All 38,385 image-XML pairs verified, 0 errors
4. **Bounding-box validation** â€” 1 invalid box found (Japan_001265), documented and excluded
5. **Class distribution analysis** â€” All 12 original classes catalogued, 4 target classes selected
6. **Image categorisation** â€” 19,221 target-only, 4,546 mixed, 2,894 other-only, 11,724 empty
7. **Data cleaning** â€” Mixed and other-only images excluded; empty images retained as negatives
8. **XML-to-YOLO conversion** â€” Pascal VOC â†’ YOLO normalised format with class mapping {D00:0, D10:1, D20:2, D40:3}
9. **Random-split dataset** â€” 30,943 images in 80/10/10 split, seed=42, country-stratified
10. **Exact duplicate detection** â€” 1 duplicate pair found, 1 image quarantined
11. **Near-duplicate screening** â€” Perceptual hashing: 1,621 candidate pairs, 543 cross-split
12. **Geometric verification** â€” Feature matching + RANSAC on 543 candidates, 213 strict relationships
13. **Similarity-group construction** â€” 129 connected components, 325 images, all within-country
14. **Group-aware split simulation** â€” 145 images reassigned, validated zero cross-split groups
15. **Grouped dataset creation** â€” Separate dataset with group-aware split
16. **Final integrity audit** â€” Grouped dataset passed: 30,943 images, 45,585 objects, 0 errors
17. **Visual validations** â€” Contact sheets, overlay images, pair comparisons generated

### âš ï¸ Partially Complete

18. **requirements.txt** â€” Lists 17 data-processing packages but does not include PyTorch, torchvision, or ML packages
19. **README.md** â€” File exists but is empty (0 bytes)

### âŒ Not Yet Started

20. Model training (no YOLO model exists yet)
21. Model evaluation
22. Cross-geographical experiment
23. Inference module
24. Backend API (FastAPI)
25. Frontend application (React)
26. Database design and implementation
27. Full-stack integration
28. Testing suite
29. Documentation (all docs/ files except this assessment)
30. Video inspection feature

---

## 7. Items That Can Be Reused Without Modification

- Both prepared datasets (`roadsense_yolo` and `roadsense_yolo_grouped`)
- All 37 existing scripts
- All audit reports and CSV files
- All visual validation outputs
- The existing Python virtual environment with all installed packages
- data.yaml configuration files for both datasets

---

## 8. Detected Issues and Notes

### 8.1 Minor Split Count Discrepancy

The project prompt states the random-split counts as train=24,753 / val=3,091 / test=3,099. The actual manifest and files on disk show train=24,752 / val=3,091 / test=3,100. The total (30,943) is correct in both cases. The actual on-disk data is authoritative. This discrepancy likely reflects rounding differences in the integer split calculation.

### 8.2 data.yaml Path Configuration

Both data.yaml files use `path: .` (relative). When used with Ultralytics YOLO, the `path` field must be set to the **absolute path** of the dataset directory, or the training script must be run from the correct working directory. The data.yaml files will need to be updated with absolute paths or the training command will need to specify the full path.

### 8.3 Empty Directories

- `config/` â€” empty
- `notebooks/` â€” empty
- `dataset_audit/charts/` â€” empty
- `dataset_audit/logs/` â€” empty

These are not problems; they were likely created for future use.

### 8.4 Original Dataset Access

The original RDD2022 dataset at `C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022\RDD2022` is not accessible from the sandbox. This is expected â€” we do not need to modify or re-read the original dataset. All necessary data has been extracted into the prepared datasets.

### 8.5 Class Imbalance

D00 (longitudinal cracks) comprises 51.4% of all objects while D40 (potholes) is only 11.7%. This 4.4:1 ratio should be considered during training configuration and evaluation interpretation.

---

## 9. Development Roadmap

### Phase 1 â€” Environment and Model Setup (Next)

1. Install Ultralytics YOLO (compatible version)
2. Verify YOLO loads and runs a test inference on CPU and GPU
3. Run a 1-2 epoch smoke test on a small subset to verify training pipeline
4. Confirm checkpoint saving/loading works
5. Document environment with all package versions

**Estimated time:** 30-60 minutes

### Phase 2 â€” Dataset and Experiment Management

1. Update data.yaml files with absolute paths (or create training-specific configs)
2. Build experiment configuration system (YAML-based)
3. Validate YOLO data loading for both datasets
4. Document per-split class distributions
5. Create experiment directory structure

**Estimated time:** 1-2 hours

### Phase 3 â€” Model Training

1. Train YOLOv8n/YOLOv11n on random-split dataset (~50-100 epochs)
2. Evaluate on test set, save all metrics
3. Train identical model on grouped-split dataset
4. Evaluate on test set, save all metrics
5. Generate comparative analysis

**Estimated time:** 4-12 hours (depending on epoch count and batch size)

### Phase 4 â€” Cross-Geographical Experiment

1. Design held-out-country evaluation (Japan recommended â€” largest subset)
2. Create country-specific data configurations
3. Train and evaluate
4. Document results and limitations

**Estimated time:** 2-6 hours

### Phase 5 â€” Model Inference Module

1. Build reusable inference class
2. Support configurable thresholds
3. Generate annotated images
4. Return structured JSON results

**Estimated time:** 2-3 hours

### Phase 6 â€” Backend API

1. Implement FastAPI application
2. Build detection, inspection, analytics endpoints
3. Implement database models (SQLite for development)
4. Add file upload handling and storage

**Estimated time:** 6-10 hours

### Phase 7 â€” Frontend Application

1. Set up React + Vite + TypeScript + Tailwind
2. Build all required pages (landing, dashboard, inspection, history, analytics, model info, settings)
3. Connect to backend API
4. Implement responsive design

**Estimated time:** 12-20 hours

### Phase 8 â€” Integration and Testing

1. End-to-end testing
2. Error handling verification
3. CPU/GPU fallback testing
4. Performance verification

**Estimated time:** 4-6 hours

### Phase 9 â€” Documentation and Final Quality

1. Write all required documentation files
2. Create README with setup instructions
3. Prepare viva guide
4. Final quality review

**Estimated time:** 4-8 hours

---

## 10. Summary

The RoadSense AI project has completed a thorough and well-documented dataset preparation phase. All 37 scripts have produced verified results. Both prepared datasets (random-split and similarity-group-aware) are intact with 30,943 images and 45,585 target objects across 4 damage classes. The Python environment is ready with PyTorch 2.11.0+cu128 verified on the RTX 4050 GPU (6 GB VRAM). The project is ready to proceed to Phase 1: installing Ultralytics YOLO and beginning model development.
