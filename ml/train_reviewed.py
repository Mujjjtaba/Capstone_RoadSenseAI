"""Fine-tune a checkpoint on grouped RDD plus reviewed local TRAIN images, preserving research runs."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from ml.evaluate_local import load_reviewed_dataset

ROOT = Path(__file__).resolve().parents[1]


def build_training_lists(rows, baseline_root):
    """Keep original grouped validation/test; reject local copies of any RDD image."""
    research = {s: sorted((baseline_root / "images" / s).glob("*")) for s in ("train", "val", "test")}
    if any(not images for images in research.values()):
        raise ValueError("Grouped RDD train, val and test folders must all be present.")
    baseline_hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for images in research.values() for p in images}
    for row in rows:
        if row["sha256"] in baseline_hashes:
            raise ValueError("Local dataset contains an exact RDD copy. Exclude it to preserve independence.")
    local_train = [Path(r["absolute_image"]) for r in rows if r["review"]["dataset_split"] == "train"]
    local_val = [r for r in rows if r["review"]["dataset_split"] == "val"]
    if not local_train or not local_val:
        raise ValueError("Allocate independent local train and validation scenes before training.")
    return {**research, "train": research["train"] + local_train}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True, help="Extracted reviewed export")
    p.add_argument("--weights", type=Path, default=ROOT / "runs/grouped_split/weights/best.pt")
    p.add_argument("--name", default="local_adaptation_v1")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, choices=[4, 8, 16], default=8)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if not args.name.startswith("local_adaptation_") or not all(c.isalnum() or c in "_-" for c in args.name):
        p.error("Use a new run name beginning local_adaptation_, with letters, digits, underscores or hyphens.")
    if args.epochs < 1 or args.workers < 0 or not args.weights.is_file():
        p.error("Need existing weights, positive epochs and non-negative workers.")
    rows = load_reviewed_dataset(args.dataset)
    lists = build_training_lists(rows, ROOT / "dataset/roadsense_yolo_grouped")
    import torch
    import ultralytics
    from ultralytics.utils import YAML
    if not torch.cuda.is_available() or ultralytics.__version__ != "8.4.220":
        p.error("Use the existing CUDA environment with ultralytics==8.4.220.")
    output = ROOT / "runs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    for split, images in lists.items():
        (output / f"{split}.txt").write_text("\n".join(i.resolve().as_posix() for i in images) + "\n")
    config = {"path": ROOT.as_posix(), **{s: (output / f"{s}.txt").as_posix() for s in lists},
              "names": {0: "D00", 1: "D10", 2: "D20", 3: "D40"}}
    YAML.save(output / "data.yaml", config)
    manifest = (args.dataset / "manifest.json").read_bytes()
    (output / "local_manifest.json").write_bytes(manifest)
    metadata = {"started_at": datetime.now(timezone.utc).isoformat(), "arguments": {k: str(v) for k, v in vars(args).items()},
                "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
                "torch": torch.__version__, "ultralytics": ultralytics.__version__,
                "gpu": torch.cuda.get_device_name(0), "counts": {s: len(v) for s, v in lists.items()},
                "selection": "Original grouped RDD validation; evaluate local validation independently before deployment."}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    from ml.inference import RoadDamageDetector
    from ml.train_adapted import isolated_dataset_io
    detector = RoadDamageDetector(args.weights)
    with isolated_dataset_io(output / "label_cache"):
        detector.model.train(data=str(output / "data.yaml"), epochs=args.epochs, batch=args.batch,
                             imgsz=640, device=0, workers=args.workers, amp=True, cache=False,
                             seed=42, deterministic=True, optimizer="AdamW", lr0=0.0005,
                             patience=10, close_mosaic=min(10, args.epochs),
                             project=str(output.parent), name=output.name, exist_ok=True)


if __name__ == "__main__":
    main()
