from pathlib import Path
from lxml import etree
from PIL import Image
import csv
import argparse
import json
import math
import tempfile
import random
import shutil

# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Convert original RDD2022 annotations into a four-class YOLO dataset.")
parser.add_argument("--source", type=Path, default=PROJECT_ROOT.parent / "RDD2022_released_through_CRDDC2022/RDD2022")
parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "dataset/roadsense_yolo")
parser.add_argument("--audit-only", action="store_true", help="Write eligibility and exclusion CSVs without copying images")
args = parser.parse_args()
SOURCE_ROOT, OUTPUT_ROOT = args.source.resolve(), args.output.resolve()

TARGET_CLASSES = {
    "D00": 0,
    "D10": 1,
    "D20": 2,
    "D40": 3
}

RANDOM_SEED = 42

# --------------------------------------------------
# 2. SAFETY CHECK
# --------------------------------------------------

if OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir()):
    raise RuntimeError(
        "Output dataset already exists and is not empty. "
        "Nothing was overwritten."
    )

# --------------------------------------------------
# 3. FIND ELIGIBLE IMAGES AND CONVERT ANNOTATIONS
# --------------------------------------------------

samples = []
excluded = []
prepared_names = set()

for country_dir in sorted(SOURCE_ROOT.iterdir()):

    if not country_dir.is_dir():
        continue

    for xml_dir in country_dir.rglob("xmls"):

        image_dir = xml_dir.parent.parent / "images"

        for xml_file in sorted(xml_dir.glob("*.xml")):

            try:
                root = etree.parse(str(xml_file)).getroot()
            except etree.XMLSyntaxError:
                excluded.append({"Country": country_dir.name, "Image": xml_file.stem, "Reason": "Malformed XML"})
                continue

            objects = root.findall("object")

            labels = [
                obj.findtext("name", default="").strip()
                for obj in objects
            ]

            has_target = any(
                label in TARGET_CLASSES for label in labels
            )

            has_other = any(
                label not in TARGET_CLASSES for label in labels
            )

            # Exclude mixed and other-only images.
            if has_other:
                reason = "Mixed target and non-target labels" if has_target else "Non-target labels only"
                excluded.append({"Country": country_dir.name, "Image": xml_file.stem, "Reason": reason})
                continue

            image_path = None

            for extension in [".jpg", ".jpeg", ".png"]:
                candidate = image_dir / (
                    xml_file.stem + extension
                )

                if candidate.is_file():
                    image_path = candidate
                    break

            if image_path is None:
                excluded.append({
                    "Country": country_dir.name,
                    "Image": xml_file.stem,
                    "Reason": "Missing image"
                })
                continue

            # Validate actual image dimensions.
            try:
                with Image.open(image_path) as image:
                    image_width, image_height = image.size
                    image.verify()
            except (OSError, SyntaxError):
                excluded.append({"Country": country_dir.name, "Image": image_path.name, "Reason": "Unreadable image"})
                continue
            try:
                xml_width = int(root.findtext("size/width"))
                xml_height = int(root.findtext("size/height"))
            except (TypeError, ValueError):
                excluded.append({"Country": country_dir.name, "Image": image_path.name, "Reason": "Invalid XML dimensions"})
                continue

            if (
                image_width != xml_width
                or image_height != xml_height
            ):
                excluded.append({
                    "Country": country_dir.name,
                    "Image": image_path.name,
                    "Reason": "Image/XML dimension mismatch"
                })
                continue

            yolo_lines = []
            invalid = False

            for obj in objects:

                label = obj.findtext(
                    "name", default=""
                ).strip()

                if label not in TARGET_CLASSES:
                    continue

                try:
                    xmin, ymin, xmax, ymax = (float(obj.findtext(f"bndbox/{key}"))
                                              for key in ("xmin", "ymin", "xmax", "ymax"))
                except (TypeError, ValueError):
                    invalid = True
                    break

                if (
                    not all(map(math.isfinite, (xmin, ymin, xmax, ymax)))
                    or xmin < 0 or ymin < 0
                    or xmax > image_width
                    or ymax > image_height
                    or xmax <= xmin
                    or ymax <= ymin
                ):
                    invalid = True
                    break

                x_center = (
                    (xmin + xmax) / 2
                ) / image_width

                y_center = (
                    (ymin + ymax) / 2
                ) / image_height

                box_width = (
                    xmax - xmin
                ) / image_width

                box_height = (
                    ymax - ymin
                ) / image_height

                yolo_lines.append(
                    f"{TARGET_CLASSES[label]} "
                    f"{x_center:.6f} "
                    f"{y_center:.6f} "
                    f"{box_width:.6f} "
                    f"{box_height:.6f}"
                )

            if invalid:
                excluded.append({
                    "Country": country_dir.name,
                    "Image": image_path.name,
                    "Reason": "Invalid target bounding box"
                })
                continue

            image_name = f"{country_dir.name}_{image_path.name}"
            label_key = Path(image_name).stem.casefold()
            if label_key in prepared_names:
                raise ValueError(f"Multiple source records map to the same YOLO label: {image_name}")
            prepared_names.add(label_key)
            samples.append({
                "country": country_dir.name,
                "image_path": image_path,
                "label_lines": yolo_lines,
                "image_name": image_name,
                "source_xml": xml_file.name,
                "object_count": len(yolo_lines)
            })

# --------------------------------------------------
# 4. COUNTRY-WISE TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

if not samples:
    raise ValueError(f"No eligible RDD images found in {SOURCE_ROOT}")
random.seed(RANDOM_SEED)

country_groups = {}

for sample in samples:
    country_groups.setdefault(
        sample["country"], []
    ).append(sample)

for country_samples in country_groups.values():

    random.shuffle(country_samples)

    total = len(country_samples)

    train_end = int(total * 0.80)
    val_end = train_end + int(total * 0.10)

    for index, sample in enumerate(country_samples):

        if index < train_end:
            sample["split"] = "train"

        elif index < val_end:
            sample["split"] = "val"

        else:
            sample["split"] = "test"

# Stage the entire build beside the destination so an interrupted copy never
# publishes a partial dataset or a manifest pointing to missing images.
OUTPUT_ROOT.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=OUTPUT_ROOT.parent) as temp:
    stage = Path(temp) / "prepared"
    stage.mkdir()
    if not args.audit_only:
        for split in ("train", "val", "test"):
            for kind in ("images", "labels"):
                (stage / kind / split).mkdir(parents=True)

    manifest = "eligible_images.csv" if args.audit_only else "dataset_manifest.csv"
    with (stage / manifest).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Country", "Original Image", "Original XML", "Prepared Image", "Split", "Target Objects"])
        for sample in samples:
            name, split = sample["image_name"], sample["split"]
            if not args.audit_only:
                shutil.copy2(sample["image_path"], stage / "images" / split / name)
                label = stage / "labels" / split / Path(name).with_suffix(".txt")
                label.write_text("".join(line + "\n" for line in sample["label_lines"]), encoding="utf-8")
            writer.writerow([sample["country"], sample["image_path"].name, sample["source_xml"],
                             name, split, sample["object_count"]])

    with (stage / "excluded_images.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["Country", "Image", "Reason"])
        writer.writeheader()
        writer.writerows(excluded)

    if not args.audit_only:
        config = {"train": "images/train", "val": "images/val", "test": "images/test", "nc": 4,
                  "names": {number: name for name, number in TARGET_CLASSES.items()}}
        (stage / "data.yaml").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # rmdir accepts only empty directories. A concurrently populated output fails here.
    if OUTPUT_ROOT.exists():
        OUTPUT_ROOT.rmdir()
    stage.rename(OUTPUT_ROOT)

# --------------------------------------------------
# 10. PRINT FINAL SUMMARY
# --------------------------------------------------

print("\nDATASET BUILDER COMPLETED")

print("Total eligible images:", len(samples))
print("Excluded images:", len(excluded))

for split in ["train", "val", "test"]:

    split_samples = [
        sample for sample in samples
        if sample["split"] == split
    ]

    print(
        split.upper(),
        "images:", len(split_samples),
        "| objects:",
        sum(s["object_count"] for s in split_samples)
    )

print("\nCOUNTRY DISTRIBUTION")

for country in sorted(country_groups):

    count = sum(
        1 for sample in samples
        if sample["country"] == country
    )

    print(country, count)

print("\nOUTPUT:", OUTPUT_ROOT.resolve())
