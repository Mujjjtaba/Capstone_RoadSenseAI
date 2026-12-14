from pathlib import Path
from collections import Counter
from PIL import Image
import pandas as pd

root = Path("dataset/roadsense_yolo_grouped")

manifest = pd.read_csv(root / "dataset_manifest.csv")

classes = Counter()
errors = []
total_boxes = 0
empty_labels = 0
total_images = 0

for split in ["train", "val", "test"]:

    image_dir = root / "images" / split
    label_dir = root / "labels" / split

    images = list(image_dir.glob("*"))
    labels = list(label_dir.glob("*.txt"))

    image_stems = {f.stem for f in images}
    label_stems = {f.stem for f in labels}

    print("\nSPLIT:", split)
    print("Images:", len(images))
    print("Labels:", len(labels))

    if image_stems != label_stems:
        errors.append(f"Image-label mismatch in {split}")

    for image in images:

        total_images += 1
        label = label_dir / (image.stem + ".txt")

        if not label.exists():
            continue

        try:
            with Image.open(image) as im:
                width, height = im.size
                im.verify()

            if width <= 0 or height <= 0:
                errors.append(f"Invalid image dimensions: {image.name}")

        except Exception as e:
            errors.append(f"Image error: {image.name}: {e}")
            continue

        lines = label.read_text().splitlines()

        if not any(line.strip() for line in lines):
            empty_labels += 1

        for number, line in enumerate(lines, 1):

            if not line.strip():
                continue

            parts = line.split()

            try:
                class_id = int(parts[0])
                values = list(map(float, parts[1:]))

                if class_id not in [0, 1, 2, 3]:
                    raise ValueError("Invalid class ID")

                if len(values) != 4:
                    raise ValueError("Expected four coordinates")

                x, y, w, h = values

                if any(v < 0 or v > 1 for v in values):
                    raise ValueError("Coordinate outside 0-1")

                if w <= 0 or h <= 0:
                    raise ValueError("Invalid box dimensions")

                classes[class_id] += 1
                total_boxes += 1

            except Exception as e:
                errors.append(
                    f"{label.name}, line {number}: {e}"
                )

print("\nFINAL AUDIT SUMMARY")
print("Total images:", total_images)
print("Manifest images:", len(manifest))
print("Total objects:", total_boxes)
print("Manifest objects:", manifest["Target Objects"].sum())
print("Empty label files:", empty_labels)
print("Class distribution:", dict(sorted(classes.items())))
print("Errors:", len(errors))

for error in errors[:20]:
    print(error)

if not errors and total_images == len(manifest) and total_boxes == manifest["Target Objects"].sum():
    print("\nPASS: GROUPED DATASET INTEGRITY VERIFIED")
else:
    print("\nAUDIT FAILED: INVESTIGATION REQUIRED")
