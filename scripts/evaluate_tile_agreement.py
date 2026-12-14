"""Evaluate additional water detections for unresolved, scene-flagged photos."""
import json
from pathlib import Path

import cv2
import numpy as np

from ml.road_scene import ROOT, observe_scene
from ml.surface_detector import CLASSES, load_surface_detector, surface_findings
from scripts.prepare_surface_detector import SURFACE_DIR
from scripts.calibrate_surface_detector import measure


def _iou(a, b):
    upper = np.maximum(a[:2], b[:2])
    lower = np.minimum(a[2:], b[2:])
    intersection = np.maximum(0, lower - upper).prod()
    return intersection / max(1e-8, (a[2:]-a[:2]).prod() + (b[2:]-b[:2]).prod() - intersection)


def tile_agreement(model, image, device):
    h,w = image.shape[:2]
    cw,ch = round(w*.65),round(h*.65)
    locations = [(x,y) for x in (0,w-cw) for y in (0,h-ch)]
    if min(cw,ch) < 64:
        return []
    tiles = [image[y:y+ch,x:x+cw] for x,y in locations]
    outputs = model.predict(tiles, imgsz=448, rect=False, conf=.15, device=device, verbose=False)
    observed, matched = [], []
    for idx, ((x,y), result) in enumerate(zip(locations,outputs)):
        for *coords, score, cls in result.boxes.data.cpu().tolist():
            if CLASSES[int(cls)] != "water_filled_pothole":
                continue
            box = np.array(coords) + [x,y,x,y]
            for previous_idx, previous, other_score in observed:
                if previous_idx != idx and _iou(box, previous) >= .4:
                    matched.append((min(score,other_score), (box+previous)/2))
            observed.append((idx,box,score))
    findings = []
    for score, box in sorted(matched, key=lambda pair:-pair[0]):
        if all(_iou(box, np.asarray(f["bbox_xyxy"])) < .4 for f in findings):
            findings.append({"kind":"water_filled_pothole", "confidence":round(score,4),
                             "bbox_xyxy":box.round(1).tolist()})
    return findings


def collect(split):
    model, _ = load_surface_detector()
    records, count = [], 0
    for name in (SURFACE_DIR / f"{split}.txt").read_text().splitlines():
        path = Path(name)
        im = cv2.imread(name)
        if surface_findings(im):
            continue
        scene = observe_scene(im)
        if not scene or scene["level"] not in {"strong","possible"}:
            continue
        h,w = im.shape[:2]
        boxes = []
        for line in (SURFACE_DIR / "labels" / split / (path.stem + ".txt")).read_text().splitlines():
            cls,x,y,bw,bh = map(float,line.split())
            if cls == 4:
                boxes.append(np.array([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]))
        count += len(boxes)
        for f in tile_agreement(model, im, None):
            overlaps = [_iou(np.asarray(f["bbox_xyxy"]),b) for b in boxes]
            match = bool(overlaps) and max(overlaps) >= .5
            if match:
                boxes.pop(int(np.argmax(overlaps)))
            records.append((f["confidence"],match,path.stem))
    return records, count


def main():
    records, count = collect("calibration")
    for threshold in np.arange(.15,.91,.025):
        threshold = round(float(threshold),3)
        result = measure(records,count,threshold)
        if result["tp"] >= 8 and result["precision"] >= .75 and result["negative_images_flagged"] <= 2:
            break
    else:
        print("No calibrated operating point for tiles.")
        return
    test, n = collect("test")
    report = {"cutoff":threshold, "calibration":result,"test":measure(test,n,threshold)}
    (ROOT / "runs/surface_v1/tile_metrics.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
