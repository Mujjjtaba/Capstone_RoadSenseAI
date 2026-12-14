# Phase 1 — Environment and Model Setup Record

**Completed:** 29 November 2026

## 1. Environment Versions

| Component | Verified Value |
|-----------|---------------|
| OS | Windows 11 |
| Python | 3.11.5 (`C:\venvs\roadsense-ai\Scripts\python.exe`) |
| PyTorch | 2.11.0+cu128 |
| Torchvision | 0.26.0+cu128 |
| Ultralytics | 8.4.220 |
| CUDA Runtime (PyTorch) | 12.8 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (6,140 MiB / 6.00 GB VRAM) |
| OpenCV | 5.1.0.95 |
| NumPy | 2.4.6 |
| Pandas | 3.1.1 |
| Pillow | 13.0.0 |

## 2. Pretrained Weights

- **Model:** `yolov8n.pt` (YOLOv8 nano, 6.2 MB)
- **Stored at:** `models/pretrained/yolov8n.pt`
- **Source:** Ultralytics GitHub release assets (`v8.4.0/yolov8n.pt`), pretrained on COCO (80 classes), fine-tuned to 4 road-damage classes (`D00`, `D10`, `D20`, `D40`).

## 3. Smoke Test Results

- **Subset:** 24 training images, 8 validation images (temporary scratch subset)
- **Settings:** `epochs=2`, `imgsz=640`, `batch=4`, `device=0`, `workers=0`, `amp=True`
- **Duration:** 0.002 hours (~7 seconds)
- **Peak GPU Memory Observed:** 0.668 GB / 6.00 GB
- **Model Summary:** 73 layers, 3,133,436 parameters, 8.6 GFLOPs
- **Checkpoints Verified:**
  - `best.pt` (6.5 MB) and `last.pt` (6.5 MB) saved
  - Reloaded `best.pt`, verified class names `{0: 'D00', 1: 'D10', 2: 'D20', 3: 'D40'}`
  - Verified both GPU (`device=0`) and CPU (`device='cpu'`) inference succeed

## 4. Important Windows / Sandbox Configuration Notes

- Set `YOLO_CONFIG_DIR` to `config/ultralytics` inside the workspace before importing `ultralytics` so settings remain project-local and avoid `AppData\Roaming\Ultralytics` permission issues.
- Pass an absolute path to `project=` in `model.train(...)` so outputs go directly to `runs/<experiment_name>` instead of `runs/detect/runs/<experiment_name>`.
- On Windows, keep `if __name__ == "__main__":` guards in training scripts when using `workers > 0`.
