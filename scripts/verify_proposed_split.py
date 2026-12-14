from pathlib import Path
import pandas as pd
from collections import Counter

root = Path("dataset/roadsense_yolo")

manifest = pd.read_csv(
    root / "proposed_group_split_simulation.csv"
)

classes = {
    0: "D00",
    1: "D10",
    2: "D20",
    3: "D40"
}

counts = Counter()
missing = []
total_manifest_objects = 0

for _, row in manifest.iterrows():

    original_split = row["Split"]
    proposed_split = row["Proposed Split"]
    image = row["Prepared Image"]
    expected = int(row["Target Objects"])

    total_manifest_objects += expected

    label_name = Path(image).stem + ".txt"

    # Read from the current/original location.
    label_path = (
        root / "labels" / original_split / label_name
    )

    if not label_path.exists():
        missing.append((original_split, image))
        continue

    for line in label_path.read_text().splitlines():

        if line.strip():

            class_id = int(line.split()[0])

            counts[
                (proposed_split, classes[class_id])
            ] += 1

print("\nOBJECT VALIDATION")
print("Manifest objects:", total_manifest_objects)
print("Counted objects:", sum(counts.values()))
print("Missing label files:", len(missing))

print("\nCLASS COUNTS BY PROPOSED SPLIT")

for split in ["train", "val", "test"]:

    print(
        split,
        {
            name: counts[(split, name)]
            for name in classes.values()
        }
    )

print("\nMISSING FILE EXAMPLES")

for item in missing[:10]:
    print(item)
