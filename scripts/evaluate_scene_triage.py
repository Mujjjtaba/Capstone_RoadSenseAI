"""Paired photo-level evaluation of the existing box detector and the deployed scene policy."""
import json
import hashlib
import io
import random
import xml.etree.ElementTree as ET
from itertools import chain
import zipfile
from collections import defaultdict
from contextlib import ExitStack

import cv2
import numpy as np
from PIL import Image

from backend.photo_assessment import assess_photo
from ml.inference import RoadDamageDetector
from ml.road_scene import ROOT, observe_scene
from ml.surface_detector import surface_findings
from scripts.train_road_scene import ARCHIVES, OUT, fingerprint, metrics


def external_potholes(rows):
    path = ROOT / "dataset/kent-potholes.zip"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != "a154cab487415c02269041f674e9e790b6ca61afc1c9ac417e9f1aae3e283a22":
            raise ValueError("Unexpected Kent archive")
    surface_rows = json.loads((ROOT / "dataset/road_surface_v1/groups.json").read_text())
    used = [int(r["phash"], 16) for r in [*rows, *surface_rows]]
    with zipfile.ZipFile(path) as archive:
        paths = sorted(n for n in archive.namelist() if n.startswith("IMG/") and n.lower().endswith(".jpg"))
        random.Random(1204).shuffle(paths)
        count = 0
        for name in paths:
            xml = "XML/" + name.split("/")[-1].rsplit(".",1)[0] + ".xml"
            if "pothole" not in [o.text for o in ET.fromstring(archive.read(xml)).findall("object/name")]:
                continue
            data = archive.read(name)
            phash = fingerprint(Image.open(io.BytesIO(data)))
            if any((phash ^ other).bit_count() <= 10 for other in used):
                continue
            used.append(phash)
            yield "kent", 1, data
            count += 1
            if count == 120:
                break


def main():
    det = RoadDamageDetector(ROOT / "runs/grouped_split/weights/best.pt")
    rows = json.loads((OUT / "predictions.json").read_text())
    counts = defaultdict(list)
    with ExitStack() as stack:
        archives = {d: stack.enter_context(zipfile.ZipFile(ROOT / "dataset" / name))
                    for d, (name, _) in ARCHIVES.items()}
        heldout = ((r["domain"], r["label"], archives[r["domain"]].read(r["name"]))
                   for r in rows if r["split"] == "test")
        for domain, label, data in chain(heldout, external_potholes(rows)):
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            boxes, _, candidates, _ = det.inspect_photo(image)
            baseline = assess_photo(boxes["detections"], candidates, .25)
            scene = observe_scene(image)
            improved = assess_photo(boxes["detections"], candidates, .25, scene, surface_findings(image))
            counts[domain].append([label, baseline.status, improved.status])
    summary = {}
    for domain, results in counts.items():
        labels = np.array([r[0] for r in results])
        summary[domain] = {}
        for idx, name in [(1, "baseline"), (2, "with_scene")]:
            states = np.array([r[idx] for r in results])
            summary[domain][name] = {
                "attention": metrics(labels, states == "attention"),
                "any_flag": metrics(labels, np.isin(states, ("attention", "possible"))),
            }
            if not np.any(labels == 0):
                for measurement in summary[domain][name].values():
                    measurement["fpr"] = None
    (OUT / "paired_test.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
