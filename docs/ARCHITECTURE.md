# System Architecture — RoadSense AI

## 1. Overview
RoadSense AI is structured as a **clean modular monolith** separating data preparation, ML training/inference, backend REST API, relational persistence, and the React web UI:

```
RoadSenseAI/
├── config/                  # Dataset YAMLs, experiment configs, split stats
├── dataset/                 # Prepared YOLO datasets (untouched by app)
├── dataset_audit/           # Original audit scripts and CSV/visual reports
├── scripts/                 # Original 22 dataset & similarity-grouping scripts
├── ml/                      # Training, evaluation, inference, prioritisation
├── backend/                 # FastAPI REST API, SQLAlchemy models, EXIF/file utils
├── database/                # SQLite database (PostgreSQL-ready via DATABASE_URL)
├── storage/                 # Uploaded originals, annotated outputs, video frames
├── frontend/                # React + TypeScript + Vite + Tailwind + Recharts UI
├── runs/                    # Experiment checkpoints, plots, metadata, test metrics
├── tests/                   # Dataset, inference, and API integration tests
└── docs/                    # Research and engineering documentation
```

## 2. Request & Inference Data Flow
1. **Upload:** User selects a road image (or inspection video) in the React UI (`/inspect`) and submits it to `POST /api/detect`.
2. **Validation & Storage:** FastAPI validates extension, file size (max 20 MB image / 100 MB video), decodes via OpenCV, assigns a UUID filename, and extracts optional EXIF GPS metadata.
3. **YOLO Inference:** `RoadDamageDetector` (`ml/inference.py`) runs YOLOv8n on CUDA (or CPU fallback), producing normalised & pixel bounding boxes, confidence scores, inference timing, and an annotated JPEG.
4. **Decision-Support Prioritisation:** `compute_maintenance_priority` (`ml/prioritisation.py`) computes a transparent rule-based score from category weights, defect count, defect area ratio, and road importance.
5. **Persistence:** When the user clicks **Save Inspection Report**, `POST /api/inspections` writes the `Inspection` and child `DetectionResult` rows to SQLite/PostgreSQL.
6. **Analytics & History:** Dashboard, History, Report, Analytics, and Model Info pages query `/api/analytics/*`, `/api/inspections`, `/api/model/info`, and `/api/experiments`.
