"""Fit/evaluate a road-condition head on frozen CLIP features. Run as a module."""
import argparse
import hashlib
import io
import json
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from ml.road_scene import ROOT, load_scene_model

ARCHIVES = {
    "internet": ("pothole-scenes.zip", "269bf7e9ae4d20140d3f2c25e74f78c45e097e030856e4b64dfc4dac4b5e11f8"),
    "rtk": ("RTK.zip", "78803e8df89eae6130139ee9c48de947edd08015fe56826c30fdacb2599841db"),
}
OUT = ROOT / "runs/road_scene"


def fingerprint(image):
    gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    low = cv2.dct(gray)[:8, :8]
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")


def make_features(exclude_dir):
    model = load_scene_model()
    if model is None:
        raise RuntimeError("Install the verified scene checkpoint before training.")
    excludes = []
    if exclude_dir:
        for path in sorted(exclude_dir.iterdir()):
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                with Image.open(path) as image:
                    excludes.append(fingerprint(image))
    rows, vectors, batch = [], [], []
    def flush():
        if batch:
            features, _ = model.features(batch)
            vectors.extend(features)
            batch.clear()

    for domain, (name, expected_hash) in ARCHIVES.items():
        path = ROOT / "dataset" / name
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
                raise ValueError(f"Unexpected dataset version: {name}")
        with zipfile.ZipFile(path) as archive:
            for entry in sorted(archive.namelist()):
                if domain == "rtk" and not entry.startswith("RTK/image/"):
                    continue
                if not entry.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    continue
                im = ImageOps.exif_transpose(Image.open(io.BytesIO(archive.read(entry)))).convert("RGB")
                phash = fingerprint(im)
                if any((phash ^ ex).bit_count() <= 10 for ex in excludes):
                    continue
                if domain == "rtk":
                    mask = np.array(Image.open(io.BytesIO(archive.read(entry.replace("/image/", "/label/")))))
                    # Author's codes.txt: standing water, pothole, crack. Patches alone are negatives.
                    label = bool(np.isin(mask, [10, 11, 12]).any())
                    group = f"rtk-block-{(int(Path(entry).stem)-1)//20}"
                else:
                    label = entry.startswith("potholes/")
                    group = entry
                rows.append(dict(domain=domain, name=entry, label=int(label), group=group, phash=hex(phash)))
                batch.append(im)
                if len(batch) == 8:
                    flush()
        flush()
    return rows, np.asarray(vectors)


def split_groups(rows, features):
    # Keep time-adjacent RTK blocks and visually matching photos in one partition.
    parents = list(range(len(rows)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    representatives = {}
    hashes = [int(r["phash"], 16) for r in rows]
    similarities = features[:, :512] @ features[:, :512].T if features is not None else None
    for i, row in enumerate(rows):
        g = row["group"]
        if g in representatives:
            parents[root(i)] = root(representatives[g])
        representatives[g] = i
        for j in range(i):
            if (hashes[i] ^ hashes[j]).bit_count() <= 8 or (similarities is not None and similarities[i, j] >= .987):
                parents[root(i)] = root(j)
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(root(i), []).append(i)
    # Stratify groups by source and majority label; balance by image counts.
    strata = {}
    for indices in groups.values():
        key = (rows[indices[0]]["domain"], sum(rows[i]["label"] for i in indices) >= len(indices)/2)
        strata.setdefault(key, []).append(indices)
    rng = random.Random(1204)
    for members in strata.values():
        rng.shuffle(members)
        members.sort(key=len, reverse=True)
        totals = np.zeros(3)
        target = np.array([.60, .20, .20]) * sum(map(len, members))
        for indices in members:
            split = int((totals / target).argmin())
            totals[split] += len(indices)
            for i in indices:
                rows[i].update(split=("train", "calibration", "test")[split], cluster=min(indices))


def metrics(labels, predicted):
    tp = int(np.sum((labels == 1) & predicted))
    fp = int(np.sum((labels == 0) & predicted))
    fn = int(np.sum((labels == 1) & ~predicted))
    tn = int(np.sum((labels == 0) & ~predicted))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=round(tp/max(1,tp+fp),3),
                recall=round(tp/max(1,tp+fn),3), fpr=round(fp/max(1,fp+tn),3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclude-dir", type=Path)
    parser.add_argument("--head", type=Path, default=OUT / "head.json")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, features = make_features(args.exclude_dir)
    split_groups(rows, features)
    labels = np.array([r["label"] for r in rows])
    splits = np.array([r["split"] for r in rows])
    domains = np.array([r["domain"] for r in rows])
    train = splits == "train"
    x = torch.from_numpy(features)
    y = torch.tensor(labels[train], dtype=torch.float32)
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([w,b], max_iter=150, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x[train] @ w + b, y) + .0002 * w.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    scores = (x @ w + b).detach().numpy()
    # Select the most sensitive alert meeting the false-alarm budget on each calibration source.
    cal = splits == "calibration"
    for threshold in sorted(set(scores[cal])):
        results = [metrics(labels[cal & (domains == d)], scores[cal & (domains == d)] >= threshold) for d in ARCHIVES]
        if all(r["fpr"] <= .05 for r in results) and metrics(labels[cal], scores[cal] >= threshold)["precision"] >= .85:
            break
    else:
        raise RuntimeError("Calibration did not support activating a scene alert.")
    report = {}
    for split in ("train", "calibration", "test"):
        report[split] = {}
        for domain in ARCHIVES:
            mask = (splits == split) & (domains == domain)
            report[split][domain] = metrics(labels[mask], scores[mask] >= threshold)
    for row, score in zip(rows, scores):
        row["logit"] = float(score)
    (OUT / "predictions.json").write_text(json.dumps(rows), encoding="utf-8")
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.head.parent.mkdir(parents=True, exist_ok=True)
    args.head.write_text(json.dumps(dict(version="clip-b32-road-scene-v1", threshold=float(threshold),
        weights=w.detach().tolist(), bias=float(b.detach()))), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
