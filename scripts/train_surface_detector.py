"""Fit the five-class supplemental detector without replacing the original RDD checkpoint."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "config/ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "true")

from ultralytics import YOLO


if __name__ == "__main__":
    model = YOLO(str(ROOT / "runs/grouped_split/weights/best.pt"))
    dest = ROOT / "runs/surface_v1"
    if dest.exists():
        raise FileExistsError(f"Existing training run: {dest}")
    model.train(data=str(ROOT / "dataset/road_surface_v1/data.yaml"), project=str(dest.parent),
                name=dest.name, epochs=18, patience=6, imgsz=448, batch=16, device=0, workers=0,
                seed=1204, optimizer="AdamW", lr0=.001, close_mosaic=3, plots=False, verbose=False)
