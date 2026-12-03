"""Score grouped validation or test images at the application's NMS and confidence settings."""
import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np

from ml.evaluate_local import match_detections
from ml.association import box_iou
from ml.inference import RoadDamageDetector
from scripts.prepare_pothole_adaptation import NAMES, read_boxes, sha256


def batches(root, rows, split, batch_size):
    batch = []
    for row in rows:
        name = row["Prepared Image"]
        image = cv2.imread(str(root / "images" / split / name))
        if image is None:
            raise ValueError(f"Unreadable image: {name}")
        # Rectangular padding agrees with single-image prediction when all shapes match.
        if batch and (image.shape != batch[0][0].shape or len(batch) == batch_size):
            yield batch
            batch = []
        h, w = image.shape[:2]
        label = root / "labels" / split / Path(name).with_suffix(".txt")
        boxes = read_boxes(label, set(NAMES))
        if len(boxes) != int(row["Target Objects"]):
            raise ValueError(f"Annotation count differs from manifest: {label}")
        truth = [{"class_id": c, "short_side_at_640": min(bw*w, bh*h) * (640 / max(w, h)),
                  "bbox_xyxy": [(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h]}
                 for c, x, y, bw, bh in boxes]
        batch.append((image, truth, row["Country"], name))
    if batch:
        yield batch


def report_class(scores, support, confidence):
    from ultralytics.utils.metrics import compute_ap
    ordered = sorted(scores, key=lambda entry: entry[0], reverse=True)
    tp = sum(hit for score, hit in ordered if score >= confidence)
    fp = sum(1 for score, hit in ordered if score >= confidence and not hit)
    ap = None
    if support:
        hits = np.cumsum([hit for _, hit in ordered])
        ap = float(compute_ap(hits / support, hits / np.arange(1, len(hits) + 1))[0]) if ordered else 0.0
    return {"support": support, "tp": tp, "fp": fp, "fn": support - tp,
            "recall": tp / support if support else None, "precision": tp / (tp + fp) if tp + fp else None,
            "ap50": ap}


def at_false_alarm_budget(scores, budget):
    """Pick the highest-recall validation threshold within budget, keeping confidence ties together."""
    tp = fp = 0
    best = {"confidence": None, "tp": 0, "fp": 0, "budget": budget}
    for score, tied in groupby(sorted(scores, reverse=True), key=lambda item: item[0]):
        hits = [hit for _, hit in tied]
        tp += sum(hits)
        fp += len(hits) - sum(hits)
        if fp > budget:
            break
        if tp > best["tp"]:
            best.update(confidence=score, tp=tp, fp=fp)
    return best


def error_record(kind, name, country, box, others):
    overlap, neighbor = max(((box_iou(box["bbox_xyxy"], obj["bbox_xyxy"]), obj) for obj in others),
                            key=lambda pair: pair[0], default=(0, None))
    neighbor = neighbor if overlap > 0 else None
    x1, y1, x2, y2 = (round(v, 2) for v in box["bbox_xyxy"])
    return {"error": kind, "image": name, "country": country, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "score": box.get("confidence"), "neighbor_class": NAMES[neighbor["class_id"]] if neighbor else "",
            "neighbor_iou": round(overlap, 4), "neighbor_score": neighbor.get("confidence") if neighbor else None}


def evaluate(root, weights, split, imgsz, confidence, batch_size, device, fp_budget, errors=None, augment=False):
    manifest = root / "dataset_manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["Proposed Split"] == split]
    if not rows or len({r["Prepared Image"] for r in rows}) != len(rows):
        raise ValueError(f"Empty split or repeated images in {split}")
    model = RoadDamageDetector(weights, device)
    start = time.monotonic()
    scores, counts = defaultdict(list), Counter()
    sizes, countries = defaultdict(Counter), defaultdict(Counter)
    for batch in batches(root, rows, split, batch_size):
        results = model.model.predict([item[0] for item in batch], imgsz=imgsz, conf=0.001, iou=0.45,
                                      device=model.device, rect=True, augment=augment, verbose=False)
        for result, (_, truth, country, name) in zip(results, batch, strict=True):
            predictions = [{"bbox_xyxy": box[:4], "confidence": box[4], "class_id": int(box[5])}
                           for box in result.boxes.data.cpu().tolist()]
            matches = set()
            for pred, idx in match_detections(predictions, truth, 0.001):
                scores[pred["class_id"]].append((pred["confidence"], idx is not None))
                if idx is not None and pred["confidence"] >= confidence:
                    matches.add(idx)
                if pred["class_id"] == 3 and pred["confidence"] >= confidence and idx is None:
                    countries[country]["fp"] += 1
                    if errors is not None:
                        errors.append(error_record("false_detection", name, country, pred, truth))
            for idx, annotation in enumerate(truth):
                c = annotation["class_id"]
                counts[c] += 1
                if c == 3:
                    if errors is not None and idx not in matches:
                        errors.append(error_record("miss", name, country, annotation, predictions))
                    side = annotation["short_side_at_640"]
                    band = "under_16" if side < 16 else ("16_to_under_32" if side < 32 else "32_or_more")
                    for counter in (sizes[band], countries[country]):
                        counter["support"] += 1
                        counter["tp"] += int(idx in matches)
    report = {"weights_sha256": sha256(weights), "manifest_sha256": sha256(manifest),
            "image_list_sha256": hashlib.sha256("\n".join(r["Prepared Image"] for r in rows).encode()).hexdigest(),
            "split": split, "images": len(rows), "imgsz": imgsz, "batch": batch_size, "confidence": confidence,
            "augmented_inference": augment,
            "nms_iou": 0.45, "match_iou": 0.5, "ap_score_floor": 0.001, "seconds": round(time.monotonic()-start, 1),
            "per_class": {name: report_class(scores[c], counts[c], confidence) for c, name in NAMES.items()},
            "potholes_by_country": countries, "potholes_by_short_side_at_640": sizes}
    if split == "val":
        report["potholes_at_validation_fp_budget"] = at_false_alarm_budget(scores[3], fp_budget)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grouped", type=Path, default=Path("dataset/roadsense_yolo_grouped"))
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--errors", type=Path, help="Optional new CSV of missed potholes and false detections")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--augment", action="store_true", help="Benchmark YOLOv8 multi-scale and flipped prediction")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--val-fp-budget", type=int, default=85, help="Maximum pothole false detections on validation")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.errors and (args.errors.exists() or args.errors.resolve() == args.output.resolve()):
        parser.error("Choose a separate new file for the error CSV.")
    if (args.output.exists() or args.batch <= 0 or args.imgsz <= 0 or args.imgsz % 32
            or args.val_fp_budget < 0 or not 0.001 <= args.confidence <= 1):
        parser.error("Supply a new output, positive batch, valid stride-32 size and confidence in [0.001, 1].")
    errors = [] if args.errors else None
    report = evaluate(args.grouped, args.weights, args.split, args.imgsz, args.confidence,
                      args.batch, args.device, args.val_fp_budget, errors, args.augment)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    if args.errors:
        args.errors.parent.mkdir(parents=True, exist_ok=True)
        with args.errors.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("error", "image", "country", "x1", "y1", "x2", "y2",
                                                        "score", "neighbor_class", "neighbor_iou", "neighbor_score"))
            writer.writeheader()
            writer.writerows(errors)
    print(json.dumps(report["per_class"], indent=2))
