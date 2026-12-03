"""
Reproducible YOLO training script for RoadSense AI.

Usage:
    python ml/train.py --experiment random_split
    python ml/train.py --experiment grouped_split
    python ml/train.py --experiment random_split --epochs 1 --batch 16 --name batch_test
"""
import argparse
import csv
import json
import os
import platform
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from filelock import FileLock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str((PROJECT_ROOT / "config" / "ultralytics").resolve()))

import torch
import ultralytics
from ultralytics import YOLO


def load_experiment_config(config_path: Path, experiment_name: str) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if experiment_name not in raw.get("experiments", {}):
        available = list(raw.get("experiments", {}).keys())
        raise ValueError(f"Unknown experiment '{experiment_name}'. Available: {available}")

    merged = dict(raw["common"])
    merged.update(raw["experiments"][experiment_name])
    return merged


def collect_environment_info() -> dict:
    info = {
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": None,
        "gpu_vram_gb": None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a RoadSense AI YOLO model.")
    parser.add_argument("--experiment", required=True, help="Experiment key in config/experiments.json")
    parser.add_argument("--config", default="config/experiments.json", help="Path to experiments JSON")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size")
    parser.add_argument("--imgsz", type=int, help="Override the input size using a multiple of 32")
    parser.add_argument("--workers", type=int, default=None, help="Override dataloader workers")
    parser.add_argument("--name", default=None, help="Override output directory name under runs/")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overwrite", action="store_true", help="Allow overwriting existing run directory")
    mode.add_argument("--resume", action="store_true", help="Restore the last completed epoch of this run")
    args = parser.parse_args()

    cfg = load_experiment_config(PROJECT_ROOT / args.config, args.experiment)
    run_name = args.name if args.name else args.experiment
    if Path(run_name).name != run_name or run_name in {".", ".."}:
        parser.error("Use a single folder name for the run.")
    runs_root = (PROJECT_ROOT / "runs").resolve()
    run_dir = runs_root / run_name
    snapshot = run_dir / "training_config.json"
    if args.resume:
        if any(value is not None for value in (args.epochs, args.imgsz, args.batch, args.workers)):
            parser.error("Resume uses the stored training configuration. Omit training overrides.")
        if not snapshot.is_file() or (run_dir / "experiment_metadata.json").exists():
            parser.error("Resume requires an interrupted run with its saved training configuration.")
        saved = json.loads(snapshot.read_text(encoding="utf-8"))
        if (saved["data"], saved["model"]) != (cfg["data"], cfg["model"]):
            parser.error("The run's dataset or starting weights differ from the chosen experiment.")
        cfg = saved
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch is not None:
        cfg["batch"] = args.batch
    if args.imgsz is not None:
        cfg["imgsz"] = args.imgsz
    if args.workers is not None:
        cfg["workers"] = args.workers

    if (min(cfg["epochs"], cfg["imgsz"]) < 1 or cfg["imgsz"] % 32 or cfg["workers"] < 0
            or (cfg["batch"] != -1 and cfg["batch"] < 1)):
        parser.error("Use positive epochs, a positive batch or -1, non-negative workers and a stride-32 image size.")
    data_yaml = (PROJECT_ROOT / cfg["data"]).resolve()
    weights_path = run_dir / "weights/last.pt" if args.resume else (PROJECT_ROOT / cfg["model"]).resolve()
    for path in (data_yaml, weights_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    run_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(run_dir / ".trainer.lock", timeout=0):
        train_run(args, cfg, run_dir, data_yaml, weights_path)


def train_run(args, cfg, run_dir, data_yaml, weights_path):
    run_name, runs_root = run_dir.name, run_dir.parent
    snapshot = run_dir / "training_config.json"
    timing = run_dir / "resume_times.json"
    if not args.resume and not args.overwrite and any(p.name != ".trainer.lock" for p in run_dir.iterdir()):
        raise FileExistsError(f"Run already contains output: {run_dir}. Choose a new name or use --overwrite.")
    if not args.resume:
        with snapshot.open("w" if args.overwrite else "x", encoding="utf-8") as stream:
            json.dump(cfg, stream, indent=2)
        if args.overwrite and timing.exists():
            timing.unlink()

    env_info = collect_environment_info()
    print("=== RoadSense AI Training ===")
    print(f"Experiment : {args.experiment}")
    print(f"Data YAML  : {data_yaml}")
    print(f"Weights    : {weights_path}")
    print(f"Output Dir : {run_dir}")
    print(f"GPU        : {env_info['gpu_name']} ({env_info['gpu_vram_gb']} GB)")
    print(f"Settings   : epochs={cfg['epochs']}, batch={cfg['batch']}, imgsz={cfg['imgsz']}, workers={cfg['workers']}")

    model = YOLO(str(weights_path))
    previous_epoch, previous_seconds = 0, 0.0
    if args.resume:
        previous_epoch = int(model.ckpt.get("epoch", -1)) + 1
        if model.ckpt.get("optimizer") is None or not 0 < previous_epoch < cfg["epochs"]:
            raise ValueError("The checkpoint has no resumable optimizer state or training is finished.")
        with (run_dir / "results.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows or int(rows[-1]["epoch"]) != previous_epoch:
            raise ValueError("The training history and checkpoint disagree about the last completed epoch.")
        # Ultralytics restarts its CSV clock at each resume. Count finished
        # epochs once even if the same epoch is interrupted multiple times.
        offsets = json.loads(timing.read_text(encoding="utf-8")) if timing.exists() else {}
        earlier = max((int(epoch) for epoch in offsets if int(epoch) < previous_epoch), default=0)
        previous_seconds = offsets.get(str(previous_epoch), offsets.get(str(earlier), 0) + float(rows[-1]["time"]))
        offsets[str(previous_epoch)] = previous_seconds
        temporary = timing.with_suffix(".tmp")
        temporary.write_text(json.dumps(offsets, indent=2), encoding="utf-8")
        temporary.replace(timing)
    start_ts = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    train_keys = ("epochs", "imgsz", "batch", "device", "workers", "amp", "cache", "seed",
                  "deterministic", "optimizer", "lr0", "patience", "plots", "save", "val",
                  "warmup_epochs", "mosaic", "close_mosaic")
    options = {key: cfg[key] for key in train_keys if key in cfg}
    cache_context = nullcontext()
    if cfg.get("isolated_cache"):
        if __package__:
            from .train_adapted import isolated_dataset_io
        else:
            from train_adapted import isolated_dataset_io
        cache_context = isolated_dataset_io(run_dir / "label_cache")
    with cache_context:
        model.train(data=str(data_yaml), project=str(runs_root), name=run_name,
                    exist_ok=True, verbose=True, resume=str(weights_path) if args.resume else False, **options)

    elapsed = round(time.perf_counter() - t0, 2)
    end_ts = datetime.now(timezone.utc).isoformat()

    peak_vram_gb = None
    if torch.cuda.is_available():
        peak_vram_gb = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)

    metadata = {
        "experiment": args.experiment,
        "run_name": run_name,
        "description": cfg.get("description", ""),
        "start_utc": datetime.fromtimestamp(snapshot.stat().st_mtime, timezone.utc).isoformat() if args.resume else start_ts,
        "end_utc": end_ts,
        "training_seconds": round(previous_seconds + elapsed, 2),
        "resumed_from_epoch": previous_epoch,
        "peak_vram_allocated_gb": peak_vram_gb,
        "environment": env_info,
        "config": cfg,
    }
    (run_dir / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"\nTraining finished in {elapsed}s. Metadata saved to {run_dir / 'experiment_metadata.json'}")


if __name__ == "__main__":
    main()
