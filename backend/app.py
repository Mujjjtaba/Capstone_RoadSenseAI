"""
FastAPI backend for RoadSense AI:
Cross-Geographical Road Damage Detection and Intelligent Maintenance Prioritisation.
"""
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.database import Base, engine, get_db
from backend.models import ConfirmedPriority, DetectionResult, Inspection
from backend.models import InspectionReview, ReviewEvent
from backend.models import SavedPhotoAssessment
from backend.photo_assessment import ATTENTION_FLOOR, PhotoAssessment, assess_photo
from backend.workflow import restore_confirmed_priorities, router as workflow_router
from backend.schemas import (
    DetectResponse,
    DetectionOut,
    InspectionCreate,
    InspectionOut,
    InspectionStatusUpdate,
)
from backend.utils import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    MAX_IMAGE_BYTES,
    MAX_VIDEO_BYTES,
    extract_exif_gps,
    generate_unique_filename,
)
from ml.inference import CLASS_DESCRIPTIONS, RoadDamageDetector
from ml.prioritisation import compute_maintenance_priority
from ml.association import associate_frames
from ml.road_scene import load_head, load_scene_model, observe_scene
from ml.surface_detector import draw_surface, load_surface_detector, surface_findings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STORAGE_ROOT = Path(os.getenv("ROADSENSE_STORAGE_ROOT", str(PROJECT_ROOT / "storage"))).resolve()
ORIGINALS_DIR = STORAGE_ROOT / "originals"
ANNOTATED_DIR = STORAGE_ROOT / "annotated"
FRAMES_DIR = STORAGE_ROOT / "frames"

for folder in (ORIGINALS_DIR, ANNOTATED_DIR, FRAMES_DIR):
    folder.mkdir(parents=True, exist_ok=True)

ALLOWED_STORAGE_FOLDERS = {
    "originals": ORIGINALS_DIR,
    "annotated": ANNOTATED_DIR,
    "frames": FRAMES_DIR,
}

# Default research model selection; an explicit environment override fails closed.
DEFAULT_CANDIDATE_WEIGHTS = [
    ("yolov8n-rdd2022-grouped", PROJECT_ROOT / "runs" / "grouped_split" / "weights" / "best.pt"),
    ("yolov8n-rdd2022-random", PROJECT_ROOT / "runs" / "random_split" / "weights" / "best.pt"),
]

detector_instance: Optional[RoadDamageDetector] = None
detector_load_error: Optional[str] = None


def resolve_detector() -> Optional[RoadDamageDetector]:
    global detector_instance, detector_load_error
    if detector_instance is not None:
        return detector_instance

    env_weights = os.getenv("ROADSENSE_WEIGHTS")
    env_device = os.getenv("ROADSENSE_DEVICE", "auto")

    candidates = []
    if env_weights:
        path = Path(env_weights)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.is_file():
            detector_load_error = f"Configured ROADSENSE_WEIGHTS checkpoint not found: {path}"
            return None
        candidates.append((os.getenv("ROADSENSE_MODEL_VERSION", "custom"), path))
    else:
        candidates.extend(DEFAULT_CANDIDATE_WEIGHTS)

    for version_name, path in candidates:
        if path.exists():
            try:
                detector_instance = RoadDamageDetector(
                    weights_path=path,
                    device=env_device,
                    model_version=version_name,
                )
                detector_load_error = None
                return detector_instance
            except Exception as exc:
                detector_load_error = f"Failed to load weights '{path.name}': {exc}"
                return None

    detector_load_error = (
        "No trained road-damage model weights found. "
        "Complete training (runs/grouped_split/weights/best.pt or runs/random_split/weights/best.pt) "
        "or set ROADSENSE_WEIGHTS."
    )
    return None


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    with Session(engine) as db, db.begin():
        restore_confirmed_priorities(db)
    resolve_detector()
    yield


app = FastAPI(
    title="RoadSense AI API",
    description="Cross-Geographical Road Damage Detection and Intelligent Maintenance Prioritisation",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(workflow_router)


def _maintenance_priority_label():
    return func.coalesce(ConfirmedPriority.label, Inspection.priority_label)


def _photo_priority(detections, road_importance, assessment):
    priority = compute_maintenance_priority(detections, road_importance)
    if (not detections and assessment.source in {"scene", "surface"}) or (detections and assessment.status == "possible"):
        priority.priority_label = "Pending field review"
        priority.decision_support_score = 0.0
        priority.disclaimer = "A photo-level or surface finding needs field verification before a repair priority can be assigned."
    return priority


def _inspection_to_out(item: Inspection) -> InspectionOut:
    confirmed = item.confirmed_priority
    return InspectionOut(
        photo_assessment=item.photo_assessment.assessment if item.photo_assessment else None,
        id=item.id,
        created_at=item.created_at,
        original_image_url=f"/api/files/originals/{item.original_filename}",
        annotated_image_url=f"/api/files/annotated/{item.annotated_filename}",
        location_source=item.location_source,
        location_name=item.location_name,
        latitude=item.latitude,
        longitude=item.longitude,
        road_importance=item.road_importance,
        priority_label=confirmed.label if confirmed else item.priority_label,
        priority_score=confirmed.score if confirmed else item.priority_score,
        priority_review_revision=confirmed.revision if confirmed else None,
        model_priority_label=item.priority_label,
        model_priority_score=item.priority_score,
        model_version=item.model_version,
        conf_threshold=item.conf_threshold,
        inference_time_ms=item.inference_time_ms,
        image_width=item.image_width,
        image_height=item.image_height,
        total_detections=item.total_detections,
        status=item.status,
        notes=item.notes,
        detections=[
            DetectionOut(
                class_id=d.class_id,
                class_name=d.class_name,
                description=d.description,
                confidence=d.confidence,
                bbox_xyxy=[d.x1, d.y1, d.x2, d.y2],
                area_ratio=d.area_ratio,
                frame_timestamp_sec=d.frame_timestamp_sec,
            )
            for d in item.detections
        ],
    )


@app.get("/api/health")
def health_check(db: Session = Depends(get_db)):
    det = resolve_detector()
    db_ok = True
    try:
        db.query(func.count(Inspection.id)).scalar()
    except Exception:
        db_ok = False

    return {
        "status": "ok" if (det is not None and db_ok) else "degraded",
        "database_connected": db_ok,
        "model_loaded": det is not None,
        "model_version": det.model_version if det else None,
        "device": det.active_device_name if det else None,
        "model_error": detector_load_error,
        "scene_model_loaded": load_head() is not None and load_scene_model() is not None,
        "surface_model_loaded": load_surface_detector() is not None,
    }


@app.get("/api/model/info")
def get_model_info():
    det = resolve_detector()
    experiments = _load_experiment_artifacts()
    head = load_head()
    surface = load_surface_detector()
    return {
        "photo_models": {
            "scene": head[0] if head and load_scene_model() is not None else None,
            "surface": surface[1]["version"] if surface else None,
            "surface_classes": list(surface[1]["thresholds"]) if surface else [],
        },
        "model_loaded": det is not None,
        "model_version": det.model_version if det else None,
        "architecture": det.architecture if det else None,
        "checkpoint_bytes": det.checkpoint_bytes if det else None,
        "parameter_count": det.parameter_count if det else None,
        "device": det.active_device_name if det else None,
        "classes": [
            {"id": 0, "code": "D00", "name": CLASS_DESCRIPTIONS["D00"]},
            {"id": 1, "code": "D10", "name": CLASS_DESCRIPTIONS["D10"]},
            {"id": 2, "code": "D20", "name": CLASS_DESCRIPTIONS["D20"]},
            {"id": 3, "code": "D40", "name": CLASS_DESCRIPTIONS["D40"]},
        ],
        "training_dataset": {
            "scope": "research_reference; active custom model may use supplemental data",
            "name": "RDD2022 (4-class cleaned subset)",
            "total_images": 30943,
            "total_objects": 45585,
            "empty_negative_images": 11724,
            "countries": [
                "China_Drone",
                "China_MotorBike",
                "Czech",
                "India",
                "Japan",
                "Norway",
                "United_States",
            ],
        },
        "experiments": experiments,
        "limitations": [
            "Trained on 4 target classes (D00, D10, D20, D40) only; other RDD2022 labels (e.g. D43, D44, D50, Repair) are not predicted.",
            "RDD2022 does not provide ground-truth damage severity, repair urgency, or traffic load labels.",
            "Maintenance priority is a transparent rule-based decision-support score, not an engineering-validated safety prediction.",
            "Model confidence measures detector certainty, not physical defect severity.",
            "Performance may vary under unseen camera angles, weather, lighting, or road surfaces outside the 7 RDD2022 subsets.",
        ],
    }


@app.post("/api/detect", response_model=DetectResponse)
async def detect_road_damage(
    file: UploadFile = File(...),
    conf_threshold: float = Form(0.25),
    iou_threshold: float = Form(0.45),
    road_importance: str = Form("local"),
):
    det = resolve_detector()
    if det is None:
        raise HTTPException(status_code=503, detail=detector_load_error or "Model not available.")

    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_IMAGE_EXTENSIONS)}",
        )

    if not (0.01 <= conf_threshold <= 0.99):
        raise HTTPException(status_code=400, detail="conf_threshold must be between 0.01 and 0.99.")
    if not (0.05 <= iou_threshold <= 0.95):
        raise HTTPException(status_code=400, detail="iou_threshold must be between 0.05 and 0.95.")

    raw_bytes = await file.read()
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 20 MB maximum size.")

    np_arr = np.frombuffer(raw_bytes, np.uint8)
    image_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded file as a valid image.")

    orig_filename = generate_unique_filename(file.filename, default_ext=".jpg")
    ann_filename = f"ann_{Path(orig_filename).stem}.jpg"

    orig_path = ORIGINALS_DIR / orig_filename
    ann_path = ANNOTATED_DIR / ann_filename

    orig_path.write_bytes(raw_bytes)
    exif_gps = extract_exif_gps(orig_path)

    started = time.perf_counter()
    result_payload, annotated_bgr, candidates, preview = det.inspect_photo(
        image_bgr=image_bgr,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )
    scene = observe_scene(image_bgr)
    surface = surface_findings(image_bgr)
    analysis_ms = round((time.perf_counter() - started) * 1000, 2)
    draw_surface(annotated_bgr, surface)
    if preview is not None:
        draw_surface(preview, surface)
    # Keep server-produced evidence with the upload so saving later uses this exact model run.
    evidence_dir = ORIGINALS_DIR / "photo_evidence"
    evidence_dir.mkdir(exist_ok=True)
    (evidence_dir / (orig_filename + ".json")).write_text(json.dumps({"scene": scene, "surface": surface}))
    cv2.imwrite(str(ann_path), annotated_bgr)
    preview_url = None
    if preview is not None:
        preview_name = f"review_{Path(orig_filename).stem}.jpg"
        if cv2.imwrite(str(ANNOTATED_DIR / preview_name), preview):
            preview_url = f"/api/files/annotated/{preview_name}"

    assessment = assess_photo(result_payload["detections"], candidates, conf_threshold, scene, surface)
    prio = _photo_priority([d for d in result_payload["detections"] if d["confidence"] >= ATTENTION_FLOOR],
                           road_importance, assessment)

    return DetectResponse(
        photo_assessment=assessment,
        analysis_size=result_payload["analysis_size"],
        review_candidates=candidates,
        review_preview_url=preview_url,
        model_version=result_payload["model_version"],
        device=result_payload["device"],
        conf_threshold=result_payload["conf_threshold"],
        iou_threshold=result_payload["iou_threshold"],
        image_width=result_payload["image_width"],
        image_height=result_payload["image_height"],
        inference_time_ms=analysis_ms,
        total_detections=result_payload["total_detections"],
        class_counts=result_payload["class_counts"],
        detections=[
            DetectionOut(
                class_id=d["class_id"],
                class_name=d["class_name"],
                description=d["description"],
                confidence=d["confidence"],
                bbox_xyxy=d["bbox_xyxy"],
                area_ratio=d["area_ratio"],
            )
            for d in result_payload["detections"]
        ],
        prioritisation=prio.to_dict(),
        original_image_url=f"/api/files/originals/{orig_filename}",
        annotated_image_url=f"/api/files/annotated/{ann_filename}",
        original_filename=orig_filename,
        annotated_filename=ann_filename,
        detected_exif_gps=exif_gps,
    )


@app.post("/api/detect/video")
async def detect_road_damage_video(
    file: UploadFile = File(...),
    conf_threshold: float = Form(0.25),
    sample_interval_sec: float = Form(1.0),
    max_frames: int = Form(20),
):
    """
    Sample frames from an uploaded road inspection video and run YOLO inference.
    Note: Does NOT perform persistent cross-frame object tracking; detections are
    reported per sampled frame timestamp to avoid double-counting claims.
    """
    det = resolve_detector()
    if det is None:
        raise HTTPException(status_code=503, detail=detector_load_error or "Model not available.")

    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing video filename.")
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}",
        )
    if not (0.01 <= conf_threshold <= 0.99):
        raise HTTPException(status_code=400, detail="conf_threshold must be between 0.01 and 0.99.")
    if sample_interval_sec < 0.2 or sample_interval_sec > 30.0:
        raise HTTPException(status_code=400, detail="sample_interval_sec must be between 0.2 and 30.0.")
    if max_frames < 1 or max_frames > 40:
        raise HTTPException(status_code=400, detail="max_frames must be between 1 and 40.")

    raw_bytes = await file.read()
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded video is empty.")
    if len(raw_bytes) > MAX_VIDEO_BYTES:
        raise HTTPException(status_code=413, detail="Video exceeds 100 MB limit.")

    video_name = generate_unique_filename(file.filename, default_ext=".mp4")
    video_path = ORIGINALS_DIR / video_name
    video_path.write_bytes(raw_bytes)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Unable to open uploaded video stream.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = round(total_video_frames / fps, 2) if fps > 0 else 0.0
    frame_step = max(1, int(round(fps * sample_interval_sec)))

    sampled_frames = []
    class_totals = {name: 0 for name in CLASS_DESCRIPTIONS}
    frame_idx = 0
    processed = 0

    try:
        while processed < max_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame_bgr = cap.read()
            if not ok:
                break

            timestamp_sec = round(frame_idx / fps, 2) if fps > 0 else 0.0
            res_payload, annotated_bgr = det.predict_image(
                image_bgr=frame_bgr,
                conf_threshold=conf_threshold,
            )
            frame_filename = f"frame_{Path(video_name).stem}_{processed:03d}.jpg"
            cv2.imwrite(str(FRAMES_DIR / frame_filename), annotated_bgr)

            for k, v in res_payload["class_counts"].items():
                class_totals[k] = class_totals.get(k, 0) + v

            sampled_frames.append({
                "frame_index": frame_idx,
                "timestamp_sec": timestamp_sec,
                "annotated_frame_url": f"/api/files/frames/{frame_filename}",
                "total_detections": res_payload["total_detections"],
                "inference_time_ms": res_payload["inference_time_ms"],
                "detections": res_payload["detections"],
            })
            processed += 1
            frame_idx += frame_step
    finally:
        cap.release()

    candidate_tracks = associate_frames(sampled_frames)
    return {
        "candidate_tracks": candidate_tracks,
        "model_version": det.model_version,
        "device": det.active_device_name,
        "video_duration_sec": duration_sec,
        "fps": round(fps, 2),
        "sample_interval_sec": sample_interval_sec,
        "sampled_frames_count": len(sampled_frames),
        "frame_level_class_counts": class_totals,
        "tracking_note": (
            "Frame counts include repeated observations. Candidate tracks link same-class boxes "
            "with IoU >= 0.5 in adjacent sampled frames. Camera motion can split or merge associations; "
            "these are review aids, not a verified count of unique physical defects."
        ),
        "frames": sampled_frames,
    }


@app.post("/api/inspections", response_model=InspectionOut, status_code=201)
def create_inspection(payload: InspectionCreate, db: Session = Depends(get_db)):
    # Sanitize filenames to single-segment names
    orig_name = Path(payload.original_filename).name
    ann_name = Path(payload.annotated_filename).name
    if not (ORIGINALS_DIR / orig_name).exists() or not (ANNOTATED_DIR / ann_name).exists():
        raise HTTPException(status_code=400, detail="Referenced image files not found in storage.")
    image = cv2.imread(str(ORIGINALS_DIR / orig_name))
    if image is None or image.shape[:2] != (payload.image_height, payload.image_width):
        raise HTTPException(422, "Image dimensions must match the stored original photo.")
    if (payload.latitude is None) != (payload.longitude is None):
        raise HTTPException(422, "Provide both latitude and longitude, or neither.")
    for d in [*payload.detections, *payload.review_candidates]:
        if len(d.bbox_xyxy) != 4 or d.class_id not in range(4) or d.class_name != list(CLASS_DESCRIPTIONS)[d.class_id]:
            raise HTTPException(422, "Invalid detection class or box.")
        x1, y1, x2, y2 = d.bbox_xyxy
        if not (0 <= x1 < x2 <= payload.image_width and 0 <= y1 < y2 <= payload.image_height):
            raise HTTPException(422, "Detection boxes must stay within the image.")
        d.area_ratio = (x2-x1)*(y2-y1)/(payload.image_width*payload.image_height)
    findings = [d.model_dump() for d in payload.detections]
    candidates = [d.model_dump() for d in payload.review_candidates]
    evidence_path = ORIGINALS_DIR / "photo_evidence" / (orig_name + ".json")
    extra = json.loads(evidence_path.read_text()) if evidence_path.is_file() else {}
    assessment = assess_photo(findings, candidates, payload.conf_threshold, extra.get("scene"), extra.get("surface", []))
    prio = _photo_priority([d for d in findings if d["confidence"] >= max(ATTENTION_FLOOR, payload.conf_threshold)],
                           payload.road_importance, assessment)

    inspection = Inspection(
        original_filename=orig_name,
        annotated_filename=ann_name,
        location_source=payload.location_source,
        location_name=payload.location_name,
        latitude=payload.latitude,
        longitude=payload.longitude,
        road_importance=payload.road_importance,
        priority_label=prio.priority_label,
        priority_score=prio.decision_support_score,
        model_version=payload.model_version,
        conf_threshold=payload.conf_threshold,
        inference_time_ms=payload.inference_time_ms,
        image_width=payload.image_width,
        image_height=payload.image_height,
        total_detections=len(payload.detections),
        status=payload.status,
        notes=payload.notes,
    )
    db.add(inspection)
    inspection.photo_assessment = SavedPhotoAssessment(assessment=assessment.model_dump())
    db.flush()

    for det in payload.detections:
        if len(det.bbox_xyxy) != 4:
            continue
        db.add(
            DetectionResult(
                inspection_id=inspection.id,
                class_id=det.class_id,
                class_name=det.class_name,
                description=det.description,
                confidence=det.confidence,
                x1=det.bbox_xyxy[0],
                y1=det.bbox_xyxy[1],
                x2=det.bbox_xyxy[2],
                y2=det.bbox_xyxy[3],
                area_ratio=det.area_ratio,
                frame_timestamp_sec=det.frame_timestamp_sec,
            )
        )

    db.commit()
    db.refresh(inspection)
    return _inspection_to_out(inspection)


@app.get("/api/inspections", response_model=list[InspectionOut])
def list_inspections(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    priority: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    q = db.query(Inspection)
    if priority:
        q = q.outerjoin(ConfirmedPriority).filter(_maintenance_priority_label() == priority)
    if status:
        q = q.filter(Inspection.status == status)
    rows = q.order_by(Inspection.created_at.desc()).offset(offset).limit(limit).all()
    return [_inspection_to_out(r) for r in rows]


@app.get("/api/inspections/{inspection_id}", response_model=InspectionOut)
def get_inspection(inspection_id: int, db: Session = Depends(get_db)):
    item = db.query(Inspection).filter(Inspection.id == inspection_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    return _inspection_to_out(item)


@app.patch("/api/inspections/{inspection_id}", response_model=InspectionOut)
def update_inspection(
    inspection_id: int, payload: InspectionStatusUpdate, db: Session = Depends(get_db)
):
    item = db.query(Inspection).filter(Inspection.id == inspection_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Inspection not found.")

    if payload.status is not None:
        item.status = payload.status
    if payload.notes is not None:
        item.notes = payload.notes
    if payload.location_name is not None:
        item.location_name = payload.location_name
        if item.location_source == "unknown" and payload.location_name.strip():
            item.location_source = "user_provided"
    if payload.road_importance is not None:
        item.road_importance = payload.road_importance
        det_dicts = [
            {"class_name": d.class_name, "area_ratio": d.area_ratio} for d in item.detections
            if not item.photo_assessment or d.confidence >= max(ATTENTION_FLOOR, item.conf_threshold)
        ]
        prio = (_photo_priority(det_dicts, payload.road_importance, PhotoAssessment.model_validate(item.photo_assessment.assessment))
                if item.photo_assessment else compute_maintenance_priority(det_dicts, payload.road_importance))
        item.priority_label = prio.priority_label
        item.priority_score = prio.decision_support_score

    db.commit()
    db.refresh(item)
    return _inspection_to_out(item)


@app.delete("/api/inspections/{inspection_id}", status_code=204)
def delete_inspection(inspection_id: int, db: Session = Depends(get_db)):
    item = db.query(Inspection).filter(Inspection.id == inspection_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    db.query(ReviewEvent).filter_by(inspection_id=inspection_id).delete()
    db.query(InspectionReview).filter_by(inspection_id=inspection_id).delete()
    db.delete(item)
    db.commit()
    return None


@app.get("/api/analytics/summary")
def analytics_summary(db: Session = Depends(get_db)):
    total_inspections = db.query(func.count(Inspection.id)).scalar() or 0
    total_defects = db.query(func.sum(Inspection.total_detections)).scalar() or 0
    avg_inf = db.query(func.avg(Inspection.inference_time_ms)).scalar() or 0.0

    prio_rows = (
        db.query(_maintenance_priority_label(), func.count(Inspection.id))
        .select_from(Inspection).outerjoin(ConfirmedPriority)
        .group_by(_maintenance_priority_label())
        .all()
    )
    priority_breakdown = {label: count for label, count in prio_rows}

    geo_count = (
        db.query(func.count(Inspection.id))
        .filter(Inspection.latitude.isnot(None), Inspection.longitude.isnot(None))
        .scalar()
        or 0
    )

    recent = db.query(Inspection).order_by(Inspection.created_at.desc()).limit(5).all()

    return {
        "data_source": "user_inspections_database",
        "total_inspections": int(total_inspections),
        "total_detected_defects": int(total_defects),
        "average_inference_ms": round(float(avg_inf), 2),
        "geotagged_inspections": int(geo_count),
        "priority_breakdown": priority_breakdown,
        "recent_inspections": [_inspection_to_out(r) for r in recent],
    }


@app.get("/api/analytics/damage-distribution")
def analytics_damage_distribution(db: Session = Depends(get_db)):
    rows = (
        db.query(DetectionResult.class_name, func.count(DetectionResult.id))
        .group_by(DetectionResult.class_name)
        .all()
    )
    counts = {name: 0 for name in CLASS_DESCRIPTIONS}
    for cls_name, cnt in rows:
        counts[cls_name] = int(cnt)

    return {
        "data_source": "user_inspections_database",
        "distribution": [
            {"code": code, "name": CLASS_DESCRIPTIONS.get(code, code), "count": count}
            for code, count in counts.items()
        ],
    }


@app.get("/api/analytics/trends")
def analytics_trends(db: Session = Depends(get_db)):
    rows = db.query(Inspection.created_at, Inspection.total_detections).order_by(Inspection.created_at.asc()).all()
    by_date: dict[str, dict] = {}
    for dt, det_count in rows:
        day = dt.strftime("%Y-%m-%d")
        if day not in by_date:
            by_date[day] = {"date": day, "inspections": 0, "defects": 0}
        by_date[day]["inspections"] += 1
        by_date[day]["defects"] += int(det_count or 0)

    return {
        "data_source": "user_inspections_database",
        "trends": list(by_date.values()),
    }


def _load_experiment_artifacts() -> dict:
    """Prefer local research artifacts, with published test results for absent runs."""
    experiments = {}
    runs_dir = PROJECT_ROOT / "runs"
    published_file = PROJECT_ROOT / "config" / "published_test_metrics.json"
    published = json.loads(published_file.read_text(encoding="utf-8")) if published_file.is_file() else {}
    for exp_key in ["random_split", "grouped_split", "held_out_japan"]:
        exp_dir = runs_dir / exp_key
        if not exp_dir.exists():
            if exp_key in published:
                experiments[exp_key] = {"name": exp_key, "source": "published",
                                        "test_metrics": published[exp_key]}
            continue
        entry = {"name": exp_key, "source": "local_run"}
        meta_file = exp_dir / "experiment_metadata.json"
        if meta_file.exists():
            entry["metadata"] = json.loads(meta_file.read_text(encoding="utf-8"))
        metrics_file = exp_dir / "test_metrics.json"
        if metrics_file.exists():
            entry["test_metrics"] = json.loads(metrics_file.read_text(encoding="utf-8"))
        experiments[exp_key] = entry

    stats_file = PROJECT_ROOT / "config" / "dataset_split_stats.json"
    dataset_stats = json.loads(stats_file.read_text(encoding="utf-8")) if stats_file.exists() else None
    return {"runs": experiments, "dataset_split_stats": dataset_stats}


@app.get("/api/experiments")
def get_experiments():
    return {
        "data_source": "research_experiments_and_datasets",
        **_load_experiment_artifacts(),
    }


@app.get("/api/files/{folder}/{filename}")
def serve_stored_file(folder: str, filename: str):
    if folder not in ALLOWED_STORAGE_FOLDERS:
        raise HTTPException(status_code=404, detail="Invalid file folder.")
    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    target = ALLOWED_STORAGE_FOLDERS[folder] / safe_name
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(path=str(target))
