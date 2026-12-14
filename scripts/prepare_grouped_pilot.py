"""Build a reproducible, country-balanced pilot from the existing grouped training split."""
import argparse
import csv
import hashlib
import json
import random
import tempfile
from collections import defaultdict
from pathlib import Path

from scripts.prepare_pothole_adaptation import NAMES, read_boxes, write_list

ROOT = Path(__file__).resolve().parents[1]
LIMITS = {"pothole": 110, "other_damage": 160, "negative": 60}


def prepare(grouped, output, seed=42):
    grouped, output = grouped.resolve(), output.resolve()
    manifest = grouped / "dataset_manifest.csv"
    if output.exists():
        raise FileExistsError(output)
    pools = defaultdict(list)
    seen = set()
    validation = []
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name, split = row["Prepared Image"], row["Proposed Split"]
            if name in seen or Path(name).name != name or split not in {"train", "val", "test"}:
                raise ValueError(f"Invalid or repeated manifest entry: {name}, {split}")
            seen.add(name)
            if split == "test":
                continue
            image = grouped / "images" / split / name
            if not image.is_file():
                raise FileNotFoundError(image)
            if split == "val":
                validation.append(image)
                continue
            label = grouped / "labels" / split / Path(name).with_suffix(".txt")
            boxes = read_boxes(label, set(NAMES))
            if len(boxes) != int(row["Target Objects"]):
                raise ValueError(f"Label count differs from manifest: {label}")
            category = "negative"
            if boxes:
                category = "pothole" if any(box[0] == 3 for box in boxes) else "other_damage"
            pools[row["Country"], category].append(image)
    if not validation or not pools:
        raise ValueError("Grouped training and validation images are required")
    rng = random.Random(seed)
    selected, counts = [], {}
    for (country, category), paths in sorted(pools.items()):
        sample = rng.sample(sorted(paths), min(LIMITS[category], len(paths)))
        selected.extend(sample)
        counts.setdefault(country, {})[category] = len(sample)
    rng.shuffle(selected)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "pilot"
        stage.mkdir()
        for split, paths in (("train", selected), ("val", sorted(validation))):
            write_list(stage / f"{split}.txt", paths)
        config = {"path": output.as_posix(), "train": "train.txt", "val": "val.txt", "names": NAMES}
        (stage / "data.yaml").write_text(json.dumps(config, indent=2), encoding="utf-8")
        summary = {"seed": seed, "selected_by_country": counts, "train_images": len(selected),
                   "val_images": len(validation), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
        (stage / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        stage.rename(output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grouped", type=Path, default=ROOT / "dataset/roadsense_yolo_grouped")
    parser.add_argument("--output", type=Path, default=ROOT / "dataset/grouped_pilot_v1")
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))
