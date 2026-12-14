# API Documentation — RoadSense AI

Interactive Swagger/OpenAPI documentation is automatically served at `/docs` when the FastAPI backend is running.

## Endpoints

### Health & Model Info
- `GET /api/health` — Returns API status, database connectivity, active model version, and compute device (`RTX 4050` or `CPU`).
- `GET /api/model/info` — Returns architecture, supported classes (`D00`, `D10`, `D20`, `D40`), dataset summary, evaluated experiment metrics, and documented limitations.
- `GET /api/experiments` returns split statistics and reserved-test metrics. Each run identifies its source as `local_run` or `published`. A checkout without local runs uses the recorded benchmark in `config/published_test_metrics.json`, including the checkpoint SHA-256. A local run awaiting evaluation is reported as pending.

### Detection
- `POST /api/detect` (`multipart/form-data`)
  - Fields: `file` (image), `conf_threshold` (0.01–0.99, default 0.25), `iou_threshold` (0.05–0.95, default 0.45), `road_importance` (`local | collector | arterial | highway`).
  - Returns detections, class counts, inference time (ms), prioritisation score/label, EXIF GPS (if present), and safe URLs `/api/files/originals/...` and `/api/files/annotated/...`.
- `POST /api/detect/video` (`multipart/form-data`)
  - Fields: `file` (video, max 100 MB), `conf_threshold`, `sample_interval_sec` (0.2–30.0), `max_frames` (1–40).
  - Samples frames at the requested interval and returns per-frame detections without claiming cross-frame object tracking.

### Inspections (CRUD)
- `POST /api/inspections` — Saves a completed detection as a persistent inspection record (`201 Created`).
- `GET /api/inspections` — Lists inspections with optional `priority`, `status`, `limit`, `offset` query parameters.
  The priority filter, recent inspections and dashboard counts use the latest confirmed decision. Each inspection returns its current `priority_label` and `priority_score`, the model-based values in `model_priority_label` and `model_priority_score`, and the revision that confirmed the priority in `priority_review_revision`. A null revision means the model recommendation is in effect.
- `GET /api/inspections/{id}` — Returns full inspection details and detection rows.
- `PATCH /api/inspections/{id}` — Updates review `status`, `notes`, `location_name`, or `road_importance`.
- `DELETE /api/inspections/{id}` — Deletes an inspection record (`204 No Content`).

### Analytics
- `GET /api/analytics/summary` — Live totals, average inference latency, geotagged count, priority breakdown, recent inspections.
- `GET /api/analytics/damage-distribution` — Counts per damage class from saved user inspections.
- `GET /api/analytics/trends` — Daily inspection and defect counts from saved user inspections.
