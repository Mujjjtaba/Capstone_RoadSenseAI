"""Download IVCNZ and build additive, zero-copy RDD + D40 manifests.

Run with the project's Python 3.11 environment; see docs/POTHOLE_ADAPTATION.md.
Existing research datasets and runs are only read, never written.
"""
import argparse
import hashlib
import json
import math
import random
import shutil
import ssl
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUPPLEMENTAL = ROOT / "dataset/pothole_supplemental"
OUTPUT = ROOT / "config/datasets/pothole_adapted"
URL = "https://github.com/jaygala24/pothole-detection/releases/download/v1.0.0/Pothole.Dataset.IVCNZ.zip"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NAMES = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_boxes(path, allowed):
    boxes = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = line.split()
        if len(row) != 5:
            raise ValueError(f"{path}:{number}: expected class x y width height")
        cls, x, y, w, h = map(float, row)
        if not all(map(math.isfinite, (cls, x, y, w, h))):
            raise ValueError(f"{path}:{number}: non-finite label")
        if cls not in allowed or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"{path}:{number}: invalid class or normalized coordinates")
        if x - w / 2 < -0.01 or x + w / 2 > 1.01 or y - h / 2 < -0.01 or y + h / 2 > 1.01:
            raise ValueError(f"{path}:{number}: box extends outside image")
        boxes.append((int(cls), x, y, w, h))
    return boxes


def download():
    SUPPLEMENTAL.mkdir(parents=True, exist_ok=True)
    archive = SUPPLEMENTAL / "Pothole.Dataset.IVCNZ.zip"
    if archive.exists():
        raise FileExistsError(f"Refusing to replace {archive}; use prepare --archive with this file.")
    temporary = archive.with_suffix(".zip.part")
    if temporary.exists():
        raise FileExistsError(f"Incomplete download exists: {temporary}; rename it before retrying.")
    request = urllib.request.Request(URL, headers={"User-Agent": "RoadSenseAI-dataset-preparation"})
    with urllib.request.urlopen(request, context=ssl.create_default_context(), timeout=120) as response:
        with temporary.open("xb") as destination:
            shutil.copyfileobj(response, destination)
    with zipfile.ZipFile(temporary) as source:
        bad = source.testzip()
        if bad:
            raise ValueError(f"Corrupt ZIP member: {bad}")
    temporary.rename(archive)
    provenance = {"url": URL, "sha256": sha256(archive), "bytes": archive.stat().st_size}
    archive.with_suffix(".source.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(provenance, indent=2))


def write_config(path, train, val, test):
    # JSON is valid YAML, and safely quotes Windows paths containing spaces.
    path.write_text(json.dumps({"path": ROOT.as_posix(), "train": train.as_posix(),
                               "val": val.as_posix(), "test": test.as_posix(),
                               "nc": 4, "names": NAMES}, indent=2), encoding="utf-8")


def write_list(path, images):
    path.write_text("".join(image.as_posix() + "\n" for image in images), encoding="utf-8")


def prepare(args):
    from PIL import Image

    prepared = SUPPLEMENTAL / "prepared"
    if OUTPUT.exists() or prepared.exists():
        raise FileExistsError("Prepared output exists; refusing to overwrite. Keep or rename it before rebuilding.")
    raw = SUPPLEMENTAL / "raw_ivcnz"
    if args.archive:
        if raw.exists():
            raise FileExistsError(f"Refusing to extract over {raw}")
        with zipfile.ZipFile(args.archive) as archive:
            for member in archive.infolist():
                target = (raw / member.filename).resolve()
                if not target.is_relative_to(raw.resolve()) or ":" in member.filename or "\\" in member.filename:
                    raise ValueError(f"Unsafe archive member: {member.filename}")
            archive.extractall(raw)
    else:
        raw = Path(args.raw).resolve()
    images = sorted(p for p in raw.rglob("*") if p.suffix.lower() in EXTENSIONS)
    if not images:
        raise ValueError(f"No images under {raw}")
    pairs = [(image, image.with_suffix(".txt")) for image in images]
    wet_images = getattr(args, "wet_images", None)
    wet_labels = getattr(args, "wet_labels", None)
    if wet_images:
        wet_root = Path(wet_images).resolve()
        wet = sorted(p for p in wet_root.rglob("*") if p.suffix.lower() in EXTENSIONS)
        if not wet:
            raise ValueError(f"No wet-dataset images under {wet_root}")
        pairs.extend((image, Path(wet_labels).resolve() / image.relative_to(wet_root).with_suffix(".txt")) for image in wet)

    grouped = ROOT / "dataset/roadsense_yolo_grouped"
    splits, hashes, rdd_d40 = {}, set(), set()
    for split in ("train", "val", "test"):
        splits[split] = sorted(p.resolve() for p in (grouped / "images" / split).rglob("*")
                               if p.suffix.lower() in EXTENSIONS)
        if not splits[split]:
            raise ValueError(f"Empty grouped split: {split}")
        print(f"Auditing {split}: {len(splits[split])} RDD images", flush=True)
        for image in splits[split]:
            hashes.add(sha256(image))
            label = grouped / "labels" / split / image.relative_to(grouped / "images" / split).with_suffix(".txt")
            boxes = read_boxes(label, {0, 1, 2, 3})
            if split == "train" and any(row[0] == 3 for row in boxes):
                rdd_d40.add(image)

    records, rejected, seen = [], [], {}
    for image, label in pairs:
        if not label.is_file():
            raise FileNotFoundError(f"Missing label (not treated as a negative): {label}")
        boxes = read_boxes(label, {args.source_class})
        if not boxes:
            raise ValueError(f"Empty supplemental label requires manual review: {label}")
        with Image.open(image) as opened:
            opened.verify()
        digest = sha256(image)
        if digest in hashes:
            rejected.append({"image": str(image), "reason": "exact duplicate of RDD"})
            continue
        normalized = "\n".join("3 " + " ".join(f"{v:.8f}" for v in box[1:]) for box in boxes) + "\n"
        if digest in seen:
            if seen[digest] != normalized:
                raise ValueError(f"Duplicate image with conflicting annotations: {image}")
            rejected.append({"image": str(image), "reason": "exact supplemental duplicate"})
            continue
        seen[digest] = normalized
        records.append((image, digest, normalized))
    if len(records) < 10:
        raise ValueError("Need at least 10 unique supplemental images for an 80/10/10 split")
    random.Random(args.seed).shuffle(records)
    n_val = max(1, round(len(records) * 0.1))
    n_test = max(1, round(len(records) * 0.1))
    supplemental = {"val": records[:n_val], "test": records[n_val:n_val + n_test],
                    "train": records[n_val + n_test:]}
    OUTPUT.mkdir(parents=True)
    manifest = []
    extra = {}
    for split, rows in supplemental.items():
        image_dir, label_dir = prepared / "images" / split, prepared / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        extra[split] = []
        for image, digest, normalized in rows:
            target = image_dir / (digest + image.suffix.lower())
            shutil.copy2(image, target)  # Only supplemental images are copied; RDD stays in place.
            (label_dir / f"{digest}.txt").write_text(normalized, encoding="utf-8")
            extra[split].append(target.resolve())
            manifest.append({"source": image.as_posix(), "sha256": digest, "split": split,
                             "image": target.as_posix(), "label_sha256": hashlib.sha256(normalized.encode()).hexdigest()})
    train = [image for image in splits["train"]
             for _ in range(args.rdd_d40_repeat if image in rdd_d40 else 1)]
    train += extra["train"] * args.supp_repeat
    random.Random(args.seed).shuffle(train)
    write_list(OUTPUT / "train.txt", train)
    for split in ("val", "test"):
        write_list(OUTPUT / f"rdd_{split}.txt", splits[split])
        write_list(OUTPUT / f"supplemental_{split}.txt", extra[split])
    write_config(OUTPUT / "data.yaml", OUTPUT / "train.txt", OUTPUT / "rdd_val.txt", OUTPUT / "rdd_test.txt")
    write_config(OUTPUT / "supplemental.yaml", OUTPUT / "train.txt", OUTPUT / "supplemental_val.txt",
                 OUTPUT / "supplemental_test.txt")
    summary = {"seed": args.seed, "source_url": URL, "source_class": args.source_class,
               "wet_dataset": {"url": "https://data.mendeley.com/datasets/tp95cdvgm8/1",
                               "images": str(wet_images), "labels": str(wet_labels)} if wet_images else None,
               "archive_sha256": sha256(Path(args.archive)) if args.archive else None,
               "rdd_counts": {s: len(v) for s, v in splits.items()},
               "supplemental_counts": {s: len(v) for s, v in extra.items()},
               "train_entries": len(train), "train_unique_images": len(set(train)),
               "rdd_d40_repeat": args.rdd_d40_repeat, "supp_repeat": args.supp_repeat,
               "rejected": rejected, "supplemental_manifest": manifest,
               "limitation": "Byte-identical deduplication only; review near duplicates, wet coverage and missing crack labels before training."}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Prepared {OUTPUT}; {len(train)} training entries. Review summary.json and supplemental images.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download")
    prep = sub.add_parser("prepare")
    source = prep.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--raw", help="Already extracted IVCNZ directory (flat paired .jpg/.txt)")
    prep.add_argument("--source-class", type=int, default=0)
    prep.add_argument("--wet-images", type=Path, help="Optional Mendeley IMG directory")
    prep.add_argument("--wet-labels", type=Path, help="Corresponding Mendeley TXT directory")
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--supp-repeat", type=int, default=2)
    prep.add_argument("--rdd-d40-repeat", type=int, default=1)
    args = parser.parse_args()
    if args.command == "download":
        download()
    else:
        if bool(args.wet_images) != bool(args.wet_labels):
            parser.error("Provide both --wet-images and --wet-labels")
        if args.supp_repeat < 1 or args.rdd_d40_repeat < 1:
            parser.error("Repeat counts must be positive integers")
        prepare(args)


if __name__ == "__main__":
    main()
