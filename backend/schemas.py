"""Pydantic schemas for RoadSense AI API."""
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field
from backend.photo_assessment import PhotoAssessment


class DetectionOut(BaseModel):
    class_id: int
    class_name: str
    description: str
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    bbox_xyxy: list[float]
    area_ratio: float
    frame_timestamp_sec: Optional[float] = None


class PrioritisationOut(BaseModel):
    priority_label: str
    decision_support_score: float
    factors: dict
    disclaimer: str


class DetectResponse(BaseModel):
    photo_assessment: PhotoAssessment
    analysis_size: int = 640
    review_candidates: list[DetectionOut] = Field(default_factory=list)
    review_preview_url: Optional[str] = None
    model_version: str
    device: str
    conf_threshold: float
    iou_threshold: float
    image_width: int
    image_height: int
    inference_time_ms: float
    total_detections: int
    class_counts: dict[str, int]
    detections: list[DetectionOut]
    prioritisation: PrioritisationOut
    original_image_url: str
    annotated_image_url: str
    original_filename: str
    annotated_filename: str
    detected_exif_gps: Optional[dict] = None


class InspectionCreate(BaseModel):
    review_candidates: list[DetectionOut] = Field(default_factory=list)
    original_filename: str
    annotated_filename: str
    model_version: str
    conf_threshold: float = Field(ge=0.01, le=0.99)
    inference_time_ms: float
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    location_source: str = "unknown"
    location_name: Optional[str] = None
    latitude: Optional[float] = Field(default=None, ge=-90, le=90, allow_inf_nan=False)
    longitude: Optional[float] = Field(default=None, ge=-180, le=180, allow_inf_nan=False)
    road_importance: str = "local"
    priority_label: str = "Low"
    priority_score: float = 0.0
    status: str = "completed"
    notes: Optional[str] = None
    detections: list[DetectionOut] = []


class InspectionStatusUpdate(BaseModel):
    status: Optional[str] = None
    notes: Optional[str] = None
    location_name: Optional[str] = None
    road_importance: Optional[str] = None


class InspectionOut(BaseModel):
    photo_assessment: Optional[PhotoAssessment] = None
    id: int
    created_at: datetime
    original_image_url: str
    annotated_image_url: str
    location_source: str
    location_name: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    road_importance: str
    priority_label: str
    priority_score: float
    priority_review_revision: Optional[int]
    model_priority_label: str
    model_priority_score: float
    model_version: str
    conf_threshold: float
    inference_time_ms: float
    image_width: int
    image_height: int
    total_detections: int
    status: str
    notes: Optional[str] = None
    detections: list[DetectionOut] = []
