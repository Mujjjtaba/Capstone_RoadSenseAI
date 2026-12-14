from pathlib import Path
import pandas as pd
import shutil

source = Path("dataset/roadsense_yolo")
destination = Path("dataset/roadsense_yolo_grouped")

manifest_path = source / "proposed_group_split_simulation.csv"

manifest = pd.read_csv(manifest_path)

if destination.exists() and any(destination.iterdir()):
    raise RuntimeError(
        "Destination already contains files. Nothing was copied."
    )

destination.mkdir(parents=True, exist_ok=True)

image_count = 0
label_count = 0
errors = []

for _, row in manifest.iterrows():

    original_split = row["Split"]
    proposed_split = row["Proposed Split"]
    image_name = row["Prepared Image"]

    source_image = (
        source / "images" / original_split / image_name
    )

    source_label = (
        source / "labels" / original_split /
        (Path(image_name).stem + ".txt")
    )

    target_image_dir = (
        destination / "images" / proposed_split
    )

    target_label_dir = (
        destination / "labels" / proposed_split
    )

    target_image_dir.mkdir(parents=True, exist_ok=True)
    target_label_dir.mkdir(parents=True, exist_ok=True)

    target_image = target_image_dir / image_name
    target_label = target_label_dir / source_label.name

    if not source_image.exists():
        errors.append(f"Missing image: {source_image}")
        continue

    if not source_label.exists():
        errors.append(f"Missing label: {source_label}")
        continue

    shutil.copy2(source_image, target_image)
    shutil.copy2(source_label, target_label)

    image_count += 1
    label_count += 1

    if image_count % 2000 == 0:
        print("Copied:", image_count)

if errors:
    print("\nERRORS:")
    for error in errors[:20]:
        print(error)
    raise RuntimeError(
        "Dataset creation incomplete. Inspect errors before proceeding."
    )

# Save the grouped manifest.
manifest.to_csv(
    destination / "dataset_manifest.csv",
    index=False
)

# Create YOLO configuration.
yaml_text = """path: .
train: images/train
val: images/val
test: images/test

nc: 4

names:
  0: D00
  1: D10
  2: D20
  3: D40
"""

(destination / "data.yaml").write_text(yaml_text)

print("\nGROUPED DATASET CREATED")
print("Images copied:", image_count)
print("Labels copied:", label_count)

for split in ["train", "val", "test"]:

    images = list(
        (destination / "images" / split).glob("*")
    )

    labels = list(
        (destination / "labels" / split).glob("*.txt")
    )

    print(
        split,
        "| images:", len(images),
        "| labels:", len(labels)
    )

print("\nOUTPUT:", destination.resolve())
