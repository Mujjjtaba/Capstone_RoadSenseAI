"""
Reusable YOLO inference module for RoadSense AI.

Kept decoupled from FastAPI so it can be tested standalone, used in CLI scripts,
or imported by the backend service.
"""
import os
import time
from pathlib import Path
from typing import Optional, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str((PROJECT_ROOT / "config" / "ultralytics").resolve()))

import cv2
import numpy as np
import torch
from ultralytics import YOLO


CLASS_DESCRIPTIONS = {
    "D00": "Longitudinal crack",
    "D10": "Transverse crack",
    "D20": "Alligator crack",
    "D40": "Pothole",
}

# Distinct high-contrast BGR colors for OpenCV drawing
CLASS_COLORS_BGR = {
    "D00": (255, 165, 0),    # Blue-ish/Orange-ish? BGR -> Orange (0, 165, 255)
    "D10": (0, 215, 255),    # Gold/Yellow
    "D20": (0, 120, 255),    # Deep Orange
    "D40": (48, 48, 255),    # Red
}
CLASS_COLORS_BGR["D00"] = (235, 150, 35)  # Clean Blue for Longitudinal crack


class RoadDamageDetector:
    """Wrapper around an Ultralytics YOLO road-damage detection checkpoint."""

    def __init__(
        self,
        weights_path: Union[str, Path],
        device: Optional[str] = None,
        model_version: str = "yolov8n-rdd2022",
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {self.weights_path}")

        if device is None or device == "auto":
            self.device = "0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = str(device)

        self.model_version = model_version
        self.model = YOLO(str(self.weights_path))
        self.checkpoint_bytes = self.weights_path.stat().st_size
        self.parameter_count = sum(parameter.numel() for parameter in self.model.model.parameters())
        self.class_names: dict[int, str] = dict(self.model.names)
        if self.class_names != {0: "D00", 1: "D10", 2: "D20", 3: "D40"}:
            raise ValueError(f"Checkpoint must use RoadSense's four class IDs and names; got {self.class_names}")

    @property
    def architecture(self) -> str:
        config = self.model.model.yaml
        # Older YOLOv8 checkpoints omit yaml_file; retain their training origin.
        origin = (self.model.ckpt or {}).get("train_args", {}).get("model", "")
        for source in (config.get("yaml_file", ""), origin):
            stem = Path(str(source)).stem.lower()
            if stem in {"yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"}:
                return f"YOLOv8{stem[-1]} (Ultralytics)"
        return "YOLO (Ultralytics; architecture unspecified in checkpoint)"

    @property
    def active_device_name(self) -> str:
        if self.device != "cpu" and torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        return "CPU"

    def inspect_photo(self, image_bgr, conf_threshold=0.25, iou_threshold=0.45):
        """Retry an empty photo at other scales, always honouring the inspection threshold."""
        result, annotated = self.predict_image(image_bgr, conf_threshold, iou_threshold)
        result["analysis_size"] = 640
        if result["detections"]:
            return result, annotated, [], None

        elapsed = result["inference_time_ms"]
        candidates, preview = [], None
        floor = min(conf_threshold, 0.10)
        for size in (320, 416):
            alternate, overlay = self.predict_image(image_bgr, floor, iou_threshold, size)
            elapsed += alternate["inference_time_ms"]
            hits = alternate["detections"]
            if not hits:
                continue
            if floor != conf_threshold and max(d["confidence"] for d in hits) >= conf_threshold:
                # Apply the original cutoff to the raw model scores and to the saved overlay.
                accepted, confirmed_overlay = self.predict_image(image_bgr, conf_threshold, iou_threshold, size)
                elapsed += accepted["inference_time_ms"]
            else:
                accepted, confirmed_overlay = alternate, overlay
            if accepted["detections"] and accepted["conf_threshold"] == conf_threshold:
                accepted.update(analysis_size=size, inference_time_ms=round(elapsed, 2))
                return accepted, confirmed_overlay, [], None
            if max(d["confidence"] for d in hits) > max((d["confidence"] for d in candidates), default=0):
                candidates, preview = hits, overlay
                result["analysis_size"] = size
        result["inference_time_ms"] = round(elapsed, 2)
        return result, annotated, candidates, preview

    def predict_image(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
    ) -> tuple[dict, np.ndarray]:
        """
        Run road-damage detection on a BGR OpenCV image.

        Returns:
            (structured_result_dict, annotated_image_bgr)
        """
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Empty or invalid image provided for inference.")

        height, width = image_bgr.shape[:2]
        img_area = float(width * height)

        t0 = time.perf_counter()
        device_arg = int(self.device) if self.device.isdigit() else self.device
        results = self.model.predict(
            source=image_bgr,
            conf=conf_threshold,
            iou=iou_threshold,
            imgsz=imgsz,
            device=device_arg,
            verbose=False,
        )
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        result = results[0]
        detections = []
        class_counts = {name: 0 for name in CLASS_DESCRIPTIONS}

        annotated = image_bgr.copy()
        thickness = max(2, int(round(min(width, height) / 300)))
        font_scale = max(0.5, min(width, height) / 900.0)

        if result.boxes is not None and len(result.boxes) > 0:
            boxes_xyxy = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)

            for box, conf, cls_id in zip(boxes_xyxy, confs, cls_ids):
                x1, y1, x2, y2 = [float(v) for v in box]
                cls_name = self.class_names.get(int(cls_id), f"class_{cls_id}")
                box_w = max(0.0, x2 - x1)
                box_h = max(0.0, y2 - y1)
                area_ratio = round((box_w * box_h) / img_area, 6) if img_area > 0 else 0.0

                detections.append({
                    "class_id": int(cls_id),
                    "class_name": cls_name,
                    "description": CLASS_DESCRIPTIONS.get(cls_name, cls_name),
                    "confidence": round(float(conf), 4),
                    "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "bbox_norm": [
                        round(((x1 + x2) / 2.0) / width, 6),
                        round(((y1 + y2) / 2.0) / height, 6),
                        round(box_w / width, 6),
                        round(box_h / height, 6),
                    ],
                    "area_ratio": area_ratio,
                })
                class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

                # Draw bounding box and readable label
                color = CLASS_COLORS_BGR.get(cls_name, (0, 255, 0))
                pt1 = (int(round(x1)), int(round(y1)))
                pt2 = (int(round(x2)), int(round(y2)))
                cv2.rectangle(annotated, pt1, pt2, color, thickness)

                label = f"{cls_name} {conf:.2f}"
                (tw, th), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
                )
                label_y1 = max(0, pt1[1] - th - baseline - 6)
                cv2.rectangle(
                    annotated,
                    (pt1[0], label_y1),
                    (pt1[0] + tw + 8, label_y1 + th + baseline + 6),
                    color,
                    -1,
                )
                cv2.putText(
                    annotated,
                    label,
                    (pt1[0] + 4, label_y1 + th + 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    max(1, thickness - 1),
                    cv2.LINE_AA,
                )

        payload = {
            "model_version": self.model_version,
            "device": self.active_device_name,
            "conf_threshold": conf_threshold,
            "iou_threshold": iou_threshold,
            "image_width": width,
            "image_height": height,
            "inference_time_ms": inference_ms,
            "total_detections": len(detections),
            "class_counts": class_counts,
            "detections": detections,
        }
        return payload, annotated
