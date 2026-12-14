"""SQLAlchemy ORM models for RoadSense AI."""
from datetime import datetime, timezone
from sqlalchemy import JSON, Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from backend.database import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Inspection(Base):
    __tablename__ = "inspections"

    id = Column(Integer, primary_key=True, index=True)
    original_filename = Column(String(255), nullable=False)
    annotated_filename = Column(String(255), nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False, index=True)

    # Location metadata (never fabricated)
    location_source = Column(String(32), default="unknown", nullable=False)
    location_name = Column(String(255), nullable=True)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)

    # Decision-support prioritisation (transparent rule-based)
    road_importance = Column(String(32), default="local", nullable=False)
    priority_label = Column(String(32), default="Low", nullable=False)
    priority_score = Column(Float, default=0.0, nullable=False)

    # Model & inference metadata
    model_version = Column(String(64), nullable=False)
    conf_threshold = Column(Float, default=0.25, nullable=False)
    inference_time_ms = Column(Float, default=0.0, nullable=False)
    image_width = Column(Integer, nullable=False)
    image_height = Column(Integer, nullable=False)
    total_detections = Column(Integer, default=0, nullable=False)

    status = Column(String(32), default="completed", nullable=False)
    notes = Column(Text, nullable=True)

    detections = relationship(
        "DetectionResult",
        back_populates="inspection",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
    confirmed_priority = relationship(
        "ConfirmedPriority", uselist=False, cascade="all, delete-orphan", lazy="joined",
    )
    photo_assessment = relationship(
        "SavedPhotoAssessment", uselist=False, cascade="all, delete-orphan", lazy="joined",
    )


class SavedPhotoAssessment(Base):
    __tablename__ = "photo_assessments"
    inspection_id = Column(Integer, ForeignKey("inspections.id", ondelete="CASCADE"), primary_key=True)
    assessment = Column(JSON, nullable=False)


class DetectionResult(Base):
    __tablename__ = "detection_results"

    id = Column(Integer, primary_key=True, index=True)
    inspection_id = Column(Integer, ForeignKey("inspections.id", ondelete="CASCADE"), nullable=False, index=True)
    class_id = Column(Integer, nullable=False)
    class_name = Column(String(16), nullable=False, index=True)
    description = Column(String(64), nullable=False)
    confidence = Column(Float, nullable=False)
    x1 = Column(Float, nullable=False)
    y1 = Column(Float, nullable=False)
    x2 = Column(Float, nullable=False)
    y2 = Column(Float, nullable=False)
    area_ratio = Column(Float, default=0.0, nullable=False)
    frame_timestamp_sec = Column(Float, nullable=True)

    inspection = relationship("Inspection", back_populates="detections")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, index=True)
    version = Column(String(64), unique=True, nullable=False)
    architecture = Column(String(64), nullable=False)
    weights_relpath = Column(String(255), nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class ExperimentRecord(Base):
    __tablename__ = "experiments"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(64), unique=True, nullable=False)
    dataset_name = Column(String(64), nullable=False)
    precision = Column(Float, nullable=True)
    recall = Column(Float, nullable=True)
    f1 = Column(Float, nullable=True)
    map50 = Column(Float, nullable=True)
    map50_95 = Column(Float, nullable=True)
    metrics_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class InspectionReview(Base):
    """Human annotations remain separate from immutable model detections."""
    __tablename__ = "inspection_reviews"
    inspection_id = Column(Integer, ForeignKey("inspections.id", ondelete="CASCADE"), primary_key=True)
    revision = Column(Integer, default=0, nullable=False)
    payload_json = Column(Text, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class ReviewEvent(Base):
    __tablename__ = "review_events"
    id = Column(Integer, primary_key=True)
    inspection_id = Column(Integer, ForeignKey("inspections.id", ondelete="CASCADE"), nullable=False, index=True)
    revision = Column(Integer, nullable=False)
    payload_json = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class ConfirmedPriority(Base):
    """Latest confirmed maintenance decision, also used for filtering and aggregation."""
    __tablename__ = "confirmed_priorities"

    inspection_id = Column(Integer, ForeignKey("inspections.id", ondelete="CASCADE"), primary_key=True)
    revision = Column(Integer, nullable=False)
    label = Column(String(32), nullable=False, index=True)
    score = Column(Float, nullable=False)
