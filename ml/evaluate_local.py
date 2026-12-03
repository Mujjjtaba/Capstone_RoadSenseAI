"""Evaluate reviewed local images at fixed confidence thresholds without writing label caches.

Run: python -m ml.evaluate_local --dataset <extracted-export> --weights <best.pt> --output <new.json>
"""
import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from ml.association import box_iou


def load_reviewed_dataset(root):
    root = Path(root).resolve()
    rows = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Dataset manifest must contain reviewed images.")
    groups, hashes, paths = {}, {}, set()
    for row in rows:
        r = row["review"]
        split = r["dataset_split"]
        image = (root / row["image"]).resolve()
        if not image.is_relative_to(root) or image in paths or split not in {"train", "val", "test"}:
            raise ValueError("Invalid or repeated dataset path/split.")
        paths.add(image)
        if not r["reviewed"] or not r["reviewer"].strip() or not r["group_id"]:
            raise ValueError("Every included image requires a confirmed reviewer and scene group.")
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        if digest != row["sha256"]:
            raise ValueError(f"Image changed after review: {image}")
        if digest in hashes:
            raise ValueError("Duplicate image content; deduplicate the export first.")
        if r["group_id"] in groups and groups[r["group_id"]] != split:
            raise ValueError("Scene group crosses dataset splits.")
        groups[r["group_id"]], hashes[digest] = split, split
        label = root / "labels" / split / (image.stem + ".txt")
        import cv2
        decoded = cv2.imread(str(image))
        if decoded is None:
            raise ValueError(f"Cannot decode {image}")
        h, w = decoded.shape[:2]
        expected = []
        for a in r["annotations"]:
            c, (x1, y1, x2, y2) = a["class_id"], a["bbox_xyxy"]
            if c not in range(4) or not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                raise ValueError("Invalid reviewed annotation.")
            expected.append(f"{c} {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}")
        if sorted(label.read_text().splitlines()) != sorted(expected):
            raise ValueError(f"Labels differ from reviewed annotations: {label}")
        row["absolute_image"] = str(image)
    return rows


def match_detections(predictions, truth, threshold, iou=0.5):
    """Yield each detection with the index of its matched annotation, or None."""
    used = set()
    for p in sorted(predictions, key=lambda p: p["confidence"], reverse=True):
        if p["confidence"] < threshold:
            continue
        candidates = [(box_iou(p["bbox_xyxy"], t["bbox_xyxy"]), i) for i, t in enumerate(truth)
                      if i not in used and t["class_id"] == p["class_id"]]
        overlap, index = max(candidates, default=(0, -1))
        if overlap >= iou:
            used.add(index)
            yield p, index
        else:
            yield p, None


def match_counts(predictions, truth, threshold, iou=0.5):
    counts = {c: {"tp": 0, "fp": 0, "fn": 0} for c in range(4)}
    for t in truth:
        counts[t["class_id"]]["fn"] += 1
    for pred, index in match_detections(predictions, truth, threshold, iou):
        count = counts[pred["class_id"]]
        if index is None:
            count["fp"] += 1
        else:
            count["tp"] += 1
            count["fn"] -= 1
    return counts


def summarise(counts):
    result = {}
    for c, n in counts.items():
        tp, fp, fn = n["tp"], n["fp"], n["fn"]
        result[f"D{['00', '10', '20', '40'][c]}"] = {
            **n, "precision": tp/(tp+fp) if tp+fp else None,
            "recall": tp/(tp+fn) if tp+fn else None,
            "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}
    return result


def evaluate(rows, detector, thresholds, split):
    import cv2
    aggregate = defaultdict(lambda: {c: {"tp": 0, "fp": 0, "fn": 0} for c in range(4)})
    records, latency = [], []
    for row in rows:
        r = row["review"]
        if r["dataset_split"] != split:
            continue
        image = cv2.imread(row["absolute_image"])
        result, _ = detector.predict_image(image, conf_threshold=min(thresholds))
        latency.append(result["inference_time_ms"])
        records.append({"inspection_id": row["inspection_id"], "sha256": row["sha256"],
                        "predictions": result["detections"], "ground_truth": r["annotations"]})
        for threshold in thresholds:
            counts = match_counts(result["detections"], r["annotations"], threshold)
            for domain in {"all", *r["conditions"]}:
                for c, n in counts.items():
                    for key, value in n.items():
                        aggregate[(threshold, domain)][c][key] += value
    if not records:
        raise ValueError(f"No reviewed images allocated to {split}.")
    return {"images": len(records), "mean_inference_ms": sum(latency)/len(latency),
            "metrics": [{"confidence": threshold, "condition": domain, "per_class": summarise(n)}
                        for (threshold, domain), n in aggregate.items()], "predictions": records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.4])
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    if not args.weights.is_file() or not all(0.01 <= t <= 0.99 for t in args.thresholds):
        p.error("Provide an existing checkpoint and confidence thresholds between 0.01 and 0.99.")
    if args.output.exists():
        p.error("Output already exists; use a new filename to preserve earlier evaluations.")
    if args.split == "test" and len(args.thresholds) != 1:
        p.error("Test evaluation requires one threshold selected using validation data.")
    rows = load_reviewed_dataset(args.dataset)
    from ml.inference import RoadDamageDetector
    detector = RoadDamageDetector(args.weights, args.device, args.weights.parent.parent.name)
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "split": args.split,
              "weights": str(args.weights.resolve()), "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
              "manifest_sha256": hashlib.sha256((args.dataset / 'manifest.json').read_bytes()).hexdigest(),
              "iou": 0.5, "note": "Fixed-threshold detection metrics; not mAP or engineering severity. Conditions can overlap.",
              **evaluate(rows, detector, args.thresholds, args.split)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(f"Evaluated {report['images']} images. Report: {args.output}")


if __name__ == "__main__":
    main()
