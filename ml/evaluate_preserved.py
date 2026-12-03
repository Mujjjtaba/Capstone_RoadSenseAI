"""Evaluate an application checkpoint on a research split with isolated caches and new output."""
import argparse
import hashlib
import json
from pathlib import Path

from ml.train_adapted import isolated_dataset_io


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("config/datasets/grouped_split.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if not args.weights.is_file() or not args.data.is_file() or args.batch < 1:
        parser.error("Existing weights and dataset YAML, and positive batch size, are required.")
    from ml.inference import RoadDamageDetector
    detector = RoadDamageDetector(args.weights)
    args.output.mkdir(parents=True, exist_ok=False)
    with isolated_dataset_io(args.output / "label_cache"):
        metrics = detector.model.val(data=str(args.data.resolve()), split=args.split, batch=args.batch,
                                     imgsz=640, device=detector.device, workers=0, cache=False,
                                     project=str(args.output.resolve().parent), name=args.output.name, exist_ok=True)
    report = {"split": args.split, "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
              "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
              "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
              "per_class": {detector.class_names[int(c)]: {
                  "precision": float(metrics.box.p[i]), "recall": float(metrics.box.r[i]),
                  "ap50": float(metrics.box.ap50[i]), "ap50_95": float(metrics.box.ap[i])}
                  for i, c in enumerate(metrics.box.ap_class_index)},
              "note": "Ultralytics curve-selected precision/recall; separate from fixed-threshold local evaluation."}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
