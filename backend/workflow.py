"""Human review, repair lifecycle and provenance-preserving dataset export."""
import hashlib
import io
import json
import math
import os
import zipfile
from datetime import date
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import update
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.photo_assessment import repair_options
from backend.models import ConfirmedPriority, Inspection, InspectionReview, ReviewEvent, utc_now
from backend.utils import generate_unique_filename, MAX_IMAGE_BYTES, ALLOWED_IMAGE_EXTENSIONS
from ml.inference import CLASS_DESCRIPTIONS
from ml.prioritisation import compute_maintenance_priority

ROOT = Path(__file__).resolve().parents[1]
ORIGINALS = Path(os.getenv("ROADSENSE_STORAGE_ROOT", str(ROOT / "storage"))).resolve() / "originals"
router = APIRouter(prefix="/api", tags=["Review and maintenance"])
CODES = list(CLASS_DESCRIPTIONS)


class Annotation(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    class_id: int = Field(ge=0, le=3)
    bbox_xyxy: list[float] = Field(min_length=4, max_length=4)


class ReviewInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    revision: int = Field(default=0, ge=0)
    reviewer: str = Field(default="", max_length=120)
    reviewed: bool = False
    annotations: list[Annotation] = Field(default_factory=list, max_length=500)
    group_id: str = Field(default="", max_length=100, pattern=r"^[A-Za-z0-9_.-]*$")
    dataset_split: Literal["exclude", "train", "val", "test"] = "exclude"
    conditions: list[Literal["dry", "wet", "water-filled", "muddy", "night", "shadow", "puddle", "intact", "other"]] = Field(default_factory=list, max_length=9)
    road_importance: Literal["local", "collector", "arterial", "highway"] = "local"
    verified_priority: Literal["", "Low", "Medium", "High", "Urgent review"] = ""
    priority_reason: str = Field(default="", max_length=2000)
    assignment: str = Field(default="", max_length=120)
    repair_status: Literal["unassigned", "assigned", "scheduled", "in_progress", "repaired", "verified"] = "unassigned"
    due_date: date | None = None
    repair_notes: str = Field(default="", max_length=5000)
    after_filename: str = Field(default="", max_length=255)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)

    @model_validator(mode="before")
    @classmethod
    def ignore_returned_repair_options(cls, data):
        # Older clients forward new response fields. Always derive advice from annotations.
        if isinstance(data, dict) and "repair_options" in data:
            return {key: value for key, value in data.items() if key != "repair_options"}
        return data

    @model_validator(mode="after")
    def coherent(self):
        if self.reviewed and not self.reviewer.strip():
            raise ValueError("A reviewer name is required to confirm annotations.")
        if self.dataset_split != "exclude" and (not self.reviewed or not self.group_id):
            raise ValueError("Dataset inclusion requires a completed review and a scene group.")
        if self.verified_priority and (not self.reviewed or not self.priority_reason.strip()):
            raise ValueError("A verified priority requires review and an explanation.")
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("Provide both latitude and longitude, or neither.")
        if self.repair_status != "unassigned" and not self.assignment.strip():
            raise ValueError("Assign a responsible person or team before progressing a repair.")
        if self.repair_status in {"repaired", "verified"} and not self.after_filename:
            raise ValueError("Upload an after-repair photo before marking repaired.")
        if self.repair_status == "verified" and not self.reviewed:
            raise ValueError("Verification requires an inspector review.")
        return self


def inspection_or_404(db, inspection_id):
    item = db.get(Inspection, inspection_id)
    if item is None:
        raise HTTPException(404, "Inspection not found.")
    return item


def annotations_for(item):
    return [{"class_id": d.class_id, "bbox_xyxy": [d.x1, d.y1, d.x2, d.y2]} for d in item.detections]


def reviewed_priority(payload, width, height):
    detections = []
    for annotation in payload["annotations"]:
        x1, y1, x2, y2 = annotation["bbox_xyxy"]
        detections.append({
            "class_name": CODES[annotation["class_id"]],
            "area_ratio": (x2 - x1) * (y2 - y1) / (width * height),
        })
    return compute_maintenance_priority(
        detections, payload["road_importance"], payload["verified_priority"] or None,
    )


def record_confirmed_priority(db, inspection_id, revision, decision):
    insert = sqlite_insert if db.get_bind().dialect.name == "sqlite" else postgres_insert
    statement = insert(ConfirmedPriority).values(
        inspection_id=inspection_id, revision=revision,
        label=decision.priority_label, score=decision.decision_support_score,
    )
    db.execute(statement.on_conflict_do_update(
        index_elements=[ConfirmedPriority.inspection_id],
        set_={name: statement.excluded[name] for name in ("revision", "label", "score")},
        where=ConfirmedPriority.revision < statement.excluded.revision,
    ))


def restore_confirmed_priorities(db):
    """Recover decisions saved by versions that only wrote review history."""
    events = (db.query(ReviewEvent, Inspection.image_width, Inspection.image_height)
              .join(Inspection, ReviewEvent.inspection_id == Inspection.id)
              .outerjoin(ConfirmedPriority, ConfirmedPriority.inspection_id == Inspection.id)
              .filter(ConfirmedPriority.inspection_id.is_(None))
              .order_by(ReviewEvent.inspection_id, ReviewEvent.revision.desc()))
    last_restored = None
    for event, width, height in events:
        if event.inspection_id == last_restored:
            continue
        payload = json.loads(event.payload_json)
        if payload["reviewed"]:
            decision = reviewed_priority(payload, width, height)
            record_confirmed_priority(db, event.inspection_id, event.revision, decision)
            last_restored = event.inspection_id


def review_out(db, item):
    row = db.get(InspectionReview, item.id)
    payload = json.loads(row.payload_json) if row else ReviewInput(
        annotations=annotations_for(item), road_importance=item.road_importance,
        latitude=item.latitude, longitude=item.longitude,
    ).model_dump(mode="json")
    payload["revision"] = row.revision if row else 0
    payload["repair_options"] = [
        option.model_dump() for option in repair_options(CODES[a["class_id"]] for a in payload["annotations"])
    ] if payload["reviewed"] else []
    payload.pop("image_sha256", None)
    payload["prioritisation"] = reviewed_priority(payload, item.image_width, item.image_height).to_dict()
    payload["updated_at"] = row.updated_at.isoformat() if row else None
    payload["after_image_url"] = f"/api/files/originals/{payload['after_filename']}" if payload["after_filename"] else None
    return payload


@router.get("/inspections/{inspection_id}/review")
def get_review(inspection_id: int, db: Session = Depends(get_db)):
    return review_out(db, inspection_or_404(db, inspection_id))


@router.put("/inspections/{inspection_id}/review")
def save_review(inspection_id: int, payload: ReviewInput, db: Session = Depends(get_db)):
    item = inspection_or_404(db, inspection_id)
    for a in payload.annotations:
        x1, y1, x2, y2 = a.bbox_xyxy
        if not all(math.isfinite(v) for v in a.bbox_xyxy) or not (0 <= x1 < x2 <= item.image_width and 0 <= y1 < y2 <= item.image_height):
            raise HTTPException(422, "Boxes must have positive area and stay within the original image.")
    if payload.after_filename:
        name = payload.after_filename
        if Path(name).name != name or "/" in name or "\\" in name or not (ORIGINALS / name).is_file():
            raise HTTPException(422, "After-repair image is missing or invalid.")
        if cv2.imread(str(ORIGINALS / name)) is None:
            raise HTTPException(422, "After-repair evidence must be an image.")
    # Similar scenes and byte-identical photos must never cross dataset splits.
    image_hash = hashlib.sha256((ORIGINALS / item.original_filename).read_bytes()).hexdigest()
    for other in db.query(InspectionReview).filter(InspectionReview.inspection_id != item.id):
        op = json.loads(other.payload_json)
        same_group = payload.group_id and op["group_id"] == payload.group_id
        if payload.dataset_split != "exclude" and op["dataset_split"] != "exclude" and (
            same_group or op.get("image_sha256") == image_hash
        ) and op["dataset_split"] != payload.dataset_split:
            raise HTTPException(409, "This scene or identical image already belongs to another dataset split.")
    data = payload.model_dump(mode="json")
    data["image_sha256"] = image_hash
    data["revision"] = payload.revision + 1
    encoded = json.dumps(data)
    now = utc_now()
    if payload.revision == 0:
        db.add(InspectionReview(inspection_id=item.id, revision=1, payload_json=encoded, updated_at=now))
    else:
        changed = db.execute(update(InspectionReview).where(
            InspectionReview.inspection_id == item.id, InspectionReview.revision == payload.revision
        ).values(revision=payload.revision + 1, payload_json=encoded, updated_at=now))
        if changed.rowcount != 1:
            db.rollback()
            raise HTTPException(409, "Another reviewer updated this record. Reload before saving.")
    db.add(ReviewEvent(inspection_id=item.id, revision=payload.revision + 1, payload_json=encoded))
    try:
        db.flush()
        if payload.reviewed:
            decision = reviewed_priority(data, item.image_width, item.image_height)
            record_confirmed_priority(db, item.id, data["revision"], decision)
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "Another reviewer updated this record. Reload before saving.")
    db.expire_all()
    return review_out(db, item)


@router.get("/inspections/{inspection_id}/review/events")
def review_events(inspection_id: int, db: Session = Depends(get_db)):
    inspection_or_404(db, inspection_id)
    return [{"revision": r.revision, "created_at": r.created_at, "review": json.loads(r.payload_json)}
            for r in db.query(ReviewEvent).filter_by(inspection_id=inspection_id).order_by(ReviewEvent.revision.desc())]


@router.post("/repair-evidence")
async def upload_evidence(file: UploadFile = File(...)):
    if not file.filename or Path(file.filename).suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(422, "Choose a supported image file.")
    raw = await file.read(MAX_IMAGE_BYTES + 1)
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(422, "Evidence must be a nonempty image under 20 MB.")
    if cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) is None:
        raise HTTPException(422, "Cannot decode evidence image.")
    name = generate_unique_filename(file.filename)
    (ORIGINALS / name).write_bytes(raw)
    return {"filename": name, "url": f"/api/files/originals/{name}"}


@router.get("/maintenance")
def maintenance(db: Session = Depends(get_db)):
    rows = []
    for item in db.query(Inspection).order_by(Inspection.created_at.desc()):
        r = review_out(db, item)
        rows.append({"inspection_id": item.id, "location_name": item.location_name,
                     "original_image_url": f"/api/files/originals/{item.original_filename}",
                     "model_detections": item.total_detections, "review": r,
                     "confirmed_priority_label": item.confirmed_priority.label if item.confirmed_priority else None})
    groups = {}
    for row in rows:
        key = row["review"]["group_id"] or f"inspection-{row['inspection_id']}"
        groups.setdefault(key, []).append(row["inspection_id"])
    return {"items": rows, "scene_groups": groups, "unique_scene_count": len(groups),
            "note": "Scene groups are inspector-confirmed locations/scenes, not a count of unique physical defects."}


def distance_m(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2-lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
    return 6371000 * 2 * math.asin(min(1, math.sqrt(h)))


@router.get("/inspections/{inspection_id}/nearby")
def nearby(inspection_id: int, db: Session = Depends(get_db)):
    item = inspection_or_404(db, inspection_id)
    current = review_out(db, item)
    results = []
    if current["latitude"] is None:
        return results
    for other in db.query(Inspection).filter(Inspection.id != item.id):
        r = review_out(db, other)
        if r["latitude"] is not None:
            distance = distance_m((current["latitude"], current["longitude"]), (r["latitude"], r["longitude"]))
            if distance <= 50:
                results.append({"id": other.id, "distance_m": round(distance, 1), "group_id": r["group_id"],
                                "created_at": other.created_at, "original_image_url": f"/api/files/originals/{other.original_filename}"})
    return sorted(results, key=lambda r: r["distance_m"])[:20]


@router.get("/datasets/reviewed/export")
def export_dataset(db: Session = Depends(get_db)):
    manifest, seen, group_splits = [], {}, {}
    output = io.BytesIO()
    total_bytes = 0
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for review in db.query(InspectionReview).order_by(InspectionReview.inspection_id):
            r = json.loads(review.payload_json)
            if not r["reviewed"] or r["dataset_split"] == "exclude":
                continue
            item = inspection_or_404(db, review.inspection_id)
            image = (ORIGINALS / item.original_filename).read_bytes()
            digest = hashlib.sha256(image).hexdigest()
            split = r["dataset_split"]
            if r["group_id"] in group_splits and group_splits[r["group_id"]] != split:
                raise HTTPException(409, "Scene groups cross splits. Correct reviews before exporting.")
            group_splits[r["group_id"]] = split
            labels = []
            for a in r["annotations"]:
                x1, y1, x2, y2 = a["bbox_xyxy"]
                labels.append(f"{a['class_id']} {(x1+x2)/2/item.image_width:.8f} {(y1+y2)/2/item.image_height:.8f} {(x2-x1)/item.image_width:.8f} {(y2-y1)/item.image_height:.8f}")
            label_text = "\n".join(sorted(labels)) + ("\n" if labels else "")
            if digest in seen:
                if seen[digest] != (split, label_text):
                    raise HTTPException(409, "Identical images have conflicting labels or splits.")
                continue
            seen[digest] = (split, label_text)
            total_bytes += len(image)
            if total_bytes > 200 * 1024 * 1024:
                raise HTTPException(413, "Export exceeds 200 MB. Exclude records or export in smaller batches.")
            name = f"inspection_{item.id}"
            suffix = Path(item.original_filename).suffix.lower()
            archive.writestr(f"images/{split}/{name}{suffix}", image)
            archive.writestr(f"labels/{split}/{name}.txt", label_text)
            manifest.append({"inspection_id": item.id, "image": f"images/{split}/{name}{suffix}",
                             "sha256": digest, "review_revision": review.revision, "review": r})
        if not manifest:
            raise HTTPException(409, "No reviewed images assigned to train, val or test yet.")
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        archive.writestr("data.yaml", "# Set path to the absolute extracted directory before training\npath: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: D00\n  1: D10\n  2: D20\n  3: D40\n")
        archive.writestr("README.txt", "Human-reviewed annotations, including confirmed negatives. Preserve scene groups across splits. Review near duplicates and fully label all four classes. Keep val/test frozen; never train on them. Dataset inclusion records a review, not redistribution rights. See docs/REVIEW_AND_MAINTENANCE.md.\n")
    return Response(output.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="roadsense_reviewed.zip"'})


@router.get("/evaluations/local")
def local_evaluations():
    """Only intentionally saved local evaluation summaries; never reinterpret research metrics."""
    reports = []
    for file in sorted((ROOT / "runs/local_evaluations").glob("*.json")):
        try:
            r = json.loads(file.read_text(encoding="utf-8"))
            reports.append({"name": file.stem, **{k: r[k] for k in (
                "created_at", "split", "images", "mean_inference_ms", "metrics", "weights_sha256", "manifest_sha256", "iou", "note")}})
        except (ValueError, KeyError, OSError):
            continue
    return {"reports": reports}
