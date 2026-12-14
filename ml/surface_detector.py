"""Supplemental detector for visibly broken pavement, water-filled holes and other surface defects."""
import hashlib
import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["cracks", "damaged_asphalt", "open_manhole", "pothole", "water_filled_pothole"]
POLICY = ROOT / "config/surface_detector.json"
WEIGHTS = ROOT / "models/road_surface_v1.pt"


@lru_cache(maxsize=1)
def load_surface_detector():
    if not POLICY.is_file() or not WEIGHTS.is_file():
        return None
    try:
        policy = json.loads(POLICY.read_text())
        with WEIGHTS.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != policy["sha256"]:
                raise ValueError("Surface checkpoint and calibration do not match")
        model = YOLO(str(WEIGHTS))
        if [model.names[i] for i in range(len(model.names))] != CLASSES:
            raise ValueError("Unexpected surface checkpoint classes")
        return model, policy
    except (OSError, ValueError, RuntimeError):
        logging.getLogger(__name__).exception("Supplemental detector unavailable")
        return None


def surface_findings(image):
    loaded = load_surface_detector()
    if loaded is None:
        return []
    model, policy = loaded
    thresholds = policy["thresholds"]
    if not thresholds:
        return []
    device = os.getenv("ROADSENSE_DEVICE", "auto")
    device = None if device == "auto" else device
    outputs = model.predict(image, imgsz=448, rect=False, conf=min(thresholds.values()),
                            device=device, verbose=False)[0]
    findings = []
    for x1, y1, x2, y2, confidence, cls in outputs.boxes.data.cpu().tolist():
        code = CLASSES[int(cls)]
        if code in thresholds and confidence >= thresholds[code]:
            findings.append({"kind": code, "confidence": round(confidence, 4),
                             "bbox_xyxy": [round(v,1) for v in (x1,y1,x2,y2)]})
    return findings


def draw_surface(image, findings):
    for finding in findings:
        x1,y1,x2,y2 = map(round, finding["bbox_xyxy"])
        color = (160, 70, 130)
        cv2.rectangle(image, (x1,y1), (x2,y2), color, 2)
        label = finding["kind"].replace("_"," ") + f' {finding["confidence"]:.2f}'
        cv2.putText(image, label, (x1, max(14,y1-3)), cv2.FONT_HERSHEY_SIMPLEX, .45, (255,255,255), 3)
        cv2.putText(image, label, (x1, max(14,y1-3)), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
