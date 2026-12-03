"""Isolated YOLOv8s adaptation and evaluation for Ultralytics 8.4.220."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "config/ultralytics_adapted"))


@contextmanager
def isolated_dataset_io(cache_dir):
    """Redirect label caches and reject JPEGs that upstream would repair in place.

    Version-specific hooks are deliberate: stop on other versions rather than
    silently writing caches beside preserved research labels.
    """
    import ultralytics
    from ultralytics.data import utils
    from ultralytics.data.dataset import YOLODataset

    if ultralytics.__version__ != "8.4.220":
        raise RuntimeError("This preservation adapter requires ultralytics==8.4.220; re-audit hooks before upgrading.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    original_load = YOLODataset._load_or_scan_cache
    original_check = utils.check_image

    def load(dataset, cache_path, cache_hash):
        key = hashlib.sha256((str(cache_path) + cache_hash).encode()).hexdigest()
        cache, exists = original_load(dataset, cache_dir / f"{key}.cache", cache_hash)
        if cache["results"][3]:
            raise ValueError("Corrupt images/labels found. Fix copies outside the research datasets; training stopped.")
        return cache, exists

    def check(image):
        # Pillow identifies JPEGs by content, not extension.
        from PIL import Image
        with Image.open(image) as opened:
            jpeg = opened.format == "JPEG"
        if jpeg:
            with open(image, "rb") as stream:
                stream.seek(-2, 2)
                if stream.read() != b"\xff\xd9":
                    raise ValueError(f"Refusing Ultralytics in-place JPEG repair: {image}")
        return original_check(image)

    with patch.object(YOLODataset, "_load_or_scan_cache", load), patch.object(utils, "check_image", check):
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate"])
    parser.add_argument("--name", default=None, help="New training run or evaluation name")
    parser.add_argument("--run", default="yolov8s_adapted", help="Adapted run to evaluate")
    parser.add_argument("--data", default="config/datasets/pothole_adapted/data.yaml")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, choices=[4, 8, 16], default=8)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    import torch
    import ultralytics
    from ultralytics import YOLO

    if ultralytics.__version__ != "8.4.220":
        parser.error("Use the existing ultralytics==8.4.220 environment")
    data = (ROOT / args.data).resolve()
    if not data.is_file():
        parser.error(f"Prepare the dataset first: missing {data}")
    run_name = (args.name or "yolov8s_adapted") if args.command == "train" else args.run
    if not run_name.startswith("yolov8s_adapted") or Path(run_name).name != run_name or "/" in run_name or "\\" in run_name:
        parser.error("Run name must be a single folder starting with yolov8s_adapted")
    run = ROOT / "runs" / run_name
    if args.command == "train":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable; activate the existing CUDA environment")
        if args.epochs < 1 or args.workers < 0:
            parser.error("Epochs must be positive and workers non-negative")
        output = run
    else:
        if not args.name or Path(args.name).name != args.name or "/" in args.name or "\\" in args.name or args.name in {".", ".."}:
            parser.error("Evaluation needs --name with a single new folder name")
        if not (run / "weights/best.pt").is_file():
            parser.error(f"Missing adapted checkpoint: {run / 'weights/best.pt'}")
        output = run / "evaluations" / args.name
    # Reserve output atomically; no overwrite/resume switch is provided.
    output.mkdir(parents=True, exist_ok=False)
    environment = {"python": platform.python_version(), "torch": torch.__version__,
                   "ultralytics": ultralytics.__version__, "cuda": torch.version.cuda,
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   "packages": sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())}
    metadata = {"purpose": "application_domain_adaptation; separate from research baselines",
                "started_utc": datetime.now(timezone.utc).isoformat(), "arguments": vars(args),
                "environment": environment, "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest()}
    # Snapshot data YAML, its manifests, and preparation provenance with hashes.
    from ultralytics.utils import YAML
    config = YAML.load(data)
    snapshots = output / "dataset_snapshot"
    snapshots.mkdir()
    for source in [data, data.parent / "summary.json"] + [Path(config[k]) for k in ("train", "val", "test")]:
        if source.is_file():
            (snapshots / source.name).write_bytes(source.read_bytes())
    (output / "adaptation_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with isolated_dataset_io(output / "label_cache"):
        if args.command == "train":
            # COCO pretrained small architecture; an n checkpoint cannot be turned into s.
            model = YOLO(str(ROOT / "models/pretrained/yolov8s.pt"))
            model.train(data=str(data), epochs=args.epochs, batch=args.batch, imgsz=640,
                        device=0, workers=args.workers, amp=True, cache=False,
                        seed=42, deterministic=True, optimizer="AdamW", lr0=0.00125,
                        patience=15, close_mosaic=10, plots=True, save=True, val=True,
                        project=str(output.parent), name=output.name, exist_ok=True)
        else:
            model = YOLO(str(run / "weights/best.pt"))
            metrics = model.val(data=str(data), split=args.split, batch=args.batch,
                                imgsz=640, device=0 if torch.cuda.is_available() else "cpu",
                                workers=args.workers, cache=False, plots=True,
                                project=str(output.parent), name=output.name, exist_ok=True)
            report = {"map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
                      "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
                      "per_class": {model.names[int(c)]: {
                          "precision": float(metrics.box.p[i]), "recall": float(metrics.box.r[i]),
                          "ap50": float(metrics.box.ap50[i]), "ap50_95": float(metrics.box.ap[i])}
                          for i, c in enumerate(metrics.box.ap_class_index)}}
            (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()  # Required Windows multiprocessing guard.
