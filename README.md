# RoadSense AI

RoadSense AI helps road inspectors decide which photographed roads need a closer look. The web application combines a four-class YOLOv8n road-damage detector, a whole-photo classifier using frozen CLIP features, and a second YOLOv8n detector for water-filled potholes. A visibly deteriorated street can receive an inspection flag even when the detectors return zero boxes.

## Inspect and review

Upload a photo to see the road-level assessment, marked defects and conditional repair options. Save the inspection with an optional location. A reviewer can correct detections, confirm maintenance priority, record a reason and track the repair. Video inspection links detections across sampled frames as candidate tracks. Repair priorities use documented rules and require field verification.

## Run locally

Use Python 3.11, Node.js 22 and npm. From the repository root on Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-runtime.txt
python -m scripts.install_scene_weights
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

The repository includes the deployed grouped and water-detector checkpoints and the fitted scene classifier head. The installer downloads and verifies the CLIP backbone once. For GPU setup, see the [recorded environment](docs/ENVIRONMENT_SETUP.md).

In a second terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open [Inspect](http://localhost:5173/inspect). The [health endpoint](http://127.0.0.1:8000/api/health) reports database and model availability. FastAPI serves the [interactive API reference](http://127.0.0.1:8000/docs).

## Datasets and demo photo

Try the [labeled road photo](data/rdd2022/examples/cracks.jpg) on the Inspect page. The [dataset guide](data/rdd2022/README.md) lists all five sources, contains the released split manifest and annotations for 30,943 RDD images, and explains how to restore either training partition from the publisher archive.

## Recorded results

| Evaluation | Result |
| --- | --- |
| Grouped RDD test, four-class box detection | 44.96% mAP50 across 3,031 images |
| Internet photos, affirmative attention | 65/66 positives flagged and 3/71 negatives flagged |
| Brazilian RTK, affirmative attention | 6/10 positives flagged and 56/190 negatives flagged |
| Independent Kent pothole photos | 119/120 positives flagged. No negatives available |
| Water-filled pothole localization | 93 matches from 112 predictions and 240 labeled holes. Precision 83.0%, recall 38.8% |

Internet and RTK holdouts informed decision-rule development. Kent measures photo-level attention. Field validation on unseen routes is still needed. See the [training data and evaluation protocol](docs/PHOTO_ASSESSMENT.md).

## Repository guide

| Directory | Contents |
| --- | --- |
| backend/ | FastAPI endpoints, SQLAlchemy persistence, evidence fusion and review workflow |
| frontend/ | React and TypeScript inspection dashboard, built with Vite |
| ml/ | Detection, scene assessment, prioritisation, training and evaluation |
| scripts/ and dataset_audit/ | Data preparation, duplicate screening, calibration and reproducibility tools |
| config/, models/ and runs/ | Experiment definitions, fitted models and selected evaluation artifacts |
| tests/ | API, inference, workflow and dataset regression tests |

Run the frontend production build with `npm run build` from frontend. Run the full Python suite with `python -m unittest discover -s tests -v` from the repository root to run the application tests. Restoring both RDD partitions also enables the filesystem integrity tests. The photo inspection demo can run without the training images.

[Dataset preparation](docs/DATA_CLEANING_AND_AUDITING.md) · [Model evaluation](docs/MODEL_EVALUATION.md) · [Review and maintenance](docs/REVIEW_AND_MAINTENANCE.md) · [User guide](docs/USER_GUIDE.md)
