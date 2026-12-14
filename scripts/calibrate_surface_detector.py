"""Select class cutoffs on calibration images, then measure those cutoffs on untouched images."""
import hashlib
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from ml.surface_detector import CLASSES, ROOT
from scripts.prepare_surface_detector import SURFACE_DIR


def collect(model, split):
    paths = [Path(p) for p in (SURFACE_DIR / f"{split}.txt").read_text().splitlines()]
    records = {code: [] for code in CLASSES}
    targets = {code: 0 for code in CLASSES}
    negatives = sum(not p.stem.startswith("bd-") for p in paths)
    for start in range(0, len(paths), 16):
        batch = paths[start:start+16]
        results = model.predict([str(p) for p in batch], imgsz=448, rect=False, conf=.10, verbose=False)
        for path, result in zip(batch, results):
            height, width = result.orig_shape
            labels = []
            for line in (SURFACE_DIR / "labels" / split / (path.stem + ".txt")).read_text().splitlines():
                cls,x,y,w,h = map(float, line.split())
                labels.append((int(cls), np.array([(x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height])))
                targets[CLASSES[int(cls)]] += 1
            taken = set()
            for *coords, score, cls in sorted(result.boxes.data.cpu().tolist(), key=lambda b: -b[4]):
                b = np.array(coords)
                best_i, best_iou = None, 0
                for i,(category, target) in enumerate(labels):
                    if category != int(cls) or i in taken:
                        continue
                    inter = np.maximum(0,np.minimum(b[2:],target[2:])-np.maximum(b[:2],target[:2])).prod()
                    union = (b[2:]-b[:2]).prod() + (target[2:]-target[:2]).prod() - inter
                    iou = inter / max(1e-8,union)
                    if iou > best_iou:
                        best_i, best_iou = i, iou
                match = best_iou >= .5
                if match:
                    taken.add(best_i)
                records[CLASSES[int(cls)]].append((score, bool(match), path.stem))
    return records, targets, negatives


def measure(records, targets, threshold):
    selected = [r for r in records if r[0] >= threshold]
    tp = sum(r[1] for r in selected)
    return dict(tp=tp, fp=len(selected)-tp, labeled=targets,
                precision=round(tp/max(1,len(selected)),3), recall=round(tp/max(1,targets),3),
                negative_images_flagged=len({r[2] for r in selected if not r[2].startswith("bd-")}))


def main():
    root = ROOT / "runs/surface_v1"
    weights = root / "weights/best.pt"
    model = YOLO(str(weights))
    records, totals, negatives = collect(model, "calibration")
    thresholds, calibration = {}, {}
    for code in CLASSES:
        for cutoff in np.arange(.25,.96,.025):
            cutoff = round(float(cutoff),3)
            metrics = measure(records[code], totals[code], cutoff)
            if metrics["precision"] >= .75 and metrics["tp"] >= 8 and metrics["negative_images_flagged"] <= .025 * negatives:
                thresholds[code], calibration[code] = cutoff, metrics
                break
    with weights.open("rb") as stream:
        policy = dict(version="surface-yolov8n-v1", sha256=hashlib.file_digest(stream, "sha256").hexdigest(), thresholds=thresholds)
    (root / "policy.json").write_text(json.dumps(policy, indent=2))
    test, counts, n = collect(model, "test")
    report = dict(calibration=calibration, calibration_negative_images=negatives, test_negative_images=n,
                  test={code: measure(test[code], counts[code], t) for code,t in thresholds.items()})
    (root / "operating_metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"thresholds": thresholds, **report}, indent=2))


if __name__ == "__main__":
    main()
