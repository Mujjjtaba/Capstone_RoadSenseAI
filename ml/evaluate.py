"""
Evaluate a trained RoadSense AI YOLO checkpoint on a specified dataset split (default: test)
and save detailed detection metrics to JSON.

Usage:
    python ml/evaluate.py --weights runs/random_split/weights/best.pt --data config/datasets/random_split.yaml --out runs/random_split/test_metrics.json
"""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str((PROJECT_ROOT / "config" / "ultralytics").resolve()))

import torch
from ultralytics import YOLO


def compute_f1(precision: float, recall: float) -> float:
    denom = precision + recall
    return (2.0 * precision * recall / denom) if denom > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLO model on a dataset split.")
    parser.add_argument("--weights", required=True, help="Path to best.pt checkpoint")
    parser.add_argument("--data", required=True, help="Path to dataset YAML")
    parser.add_argument("--split", default="test", choices=["val", "test"], help="Dataset split to evaluate")
    parser.add_argument("--batch", type=int, default=16, help="Validation batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--device", default="0", help="CUDA device id or 'cpu'")
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers")
    parser.add_argument("--out", required=True, help="Output JSON path for metrics")
    args = parser.parse_args()

    weights_path = Path(args.weights).resolve()
    data_yaml = Path(args.data).resolve()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    eval_dir = out_path.parent / f"eval_{args.split}"
    model = YOLO(str(weights_path))

    device_arg = int(args.device) if args.device.isdigit() else args.device
    metrics = model.val(
        data=str(data_yaml),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device_arg,
        workers=args.workers,
        plots=True,
        project=str(out_path.parent.resolve()),
        name=f"eval_{args.split}",
        exist_ok=True,
        verbose=True,
    )

    box = metrics.box
    mean_p = float(box.mp)
    mean_r = float(box.mr)
    mean_f1 = compute_f1(mean_p, mean_r)

    per_class = {}
    names = model.names
    for idx, cls_idx in enumerate(box.ap_class_index):
        cls_name = names[int(cls_idx)]
        p_c = float(box.p[idx])
        r_c = float(box.r[idx])
        per_class[cls_name] = {
            "class_id": int(cls_idx),
            "precision": round(p_c, 6),
            "recall": round(r_c, 6),
            "f1": round(compute_f1(p_c, r_c), 6),
            "ap50": round(float(box.ap50[idx]), 6),
            "ap50_95": round(float(box.ap[idx]), 6),
        }

    speed_ms = {k: round(float(v), 3) for k, v in metrics.speed.items()}
    model_size_mb = round(weights_path.stat().st_size / (1024 ** 2), 3)

    report = {
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "weights": str(weights_path.relative_to(PROJECT_ROOT)) if weights_path.is_relative_to(PROJECT_ROOT) else str(weights_path),
        "data_yaml": str(data_yaml.relative_to(PROJECT_ROOT)) if data_yaml.is_relative_to(PROJECT_ROOT) else str(data_yaml),
        "split": args.split,
        "imgsz": args.imgsz,
        "device": str(device_arg),
        "cuda_available": torch.cuda.is_available(),
        "model_size_mb": model_size_mb,
        "overall": {
            "precision": round(mean_p, 6),
            "recall": round(mean_r, 6),
            "f1": round(mean_f1, 6),
            "map50": round(float(box.map50), 6),
            "map50_95": round(float(box.map), 6),
        },
        "per_class": per_class,
        "speed_ms_per_image": speed_ms,
        "eval_plots_dir": str(eval_dir),
    }

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nEvaluation saved to {out_path}")
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
