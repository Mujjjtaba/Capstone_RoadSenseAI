from pathlib import Path
import pandas as pd
from collections import Counter

root = Path("dataset/roadsense_yolo")

manifest = pd.read_csv(root / "dataset_manifest.csv")
groups = pd.read_csv(root / "similarity_group_membership.csv")

# Map prepared image names to their original split.
original = dict(zip(manifest["Prepared Image"], manifest["Split"]))

# Count images in each proposed group.
assignments = {}

for group_id, group in groups.groupby("Group ID"):

    split_counts = Counter(
        original[name]
        for name in group["Image"]
    )

    # Majority split becomes the proposed destination.
    maximum = max(split_counts.values())

    winners = [
        split for split, count in split_counts.items()
        if count == maximum
    ]

    # Deterministic tie-breaking: train, then val, then test.
    priority = {"train": 0, "val": 1, "test": 2}

    destination = sorted(
        winners,
        key=lambda x: priority[x]
    )[0]

    for name in group["Image"]:
        assignments[name] = destination

# Build simulated manifest.
simulated = manifest.copy()

simulated["Proposed Split"] = simulated["Prepared Image"].map(
    lambda name: assignments.get(name, original[name])
)

simulated["Moved"] = (
    simulated["Split"] != simulated["Proposed Split"]
)

print("\nOVERALL SPLIT COMPARISON")

print("Current:")
print(manifest["Split"].value_counts().sort_index().to_string())

print("\nProposed:")
print(simulated["Proposed Split"].value_counts().sort_index().to_string())

print("\nIMAGES MOVED:", int(simulated["Moved"].sum()))

print("\nCOUNTRY-WISE PROPOSED SPLITS")

print(
    simulated.groupby(["Country", "Proposed Split"])
    .size()
    .unstack(fill_value=0)
    .to_string()
)

print("\nPROPOSED CLASS COUNTS")

class_map = {
    0: "D00",
    1: "D10",
    2: "D20",
    3: "D40"
}

class_counts = Counter()

for row in simulated.itertuples(index=False):

    label = (
        root / "labels" /
        row[6] /
        (row[3].rsplit(".", 1)[0] + ".txt")
    )

    if not label.exists():
        continue

    for line in label.read_text().splitlines():

        if line.strip():
            class_id = int(line.split()[0])
            class_counts[(row[6], class_map[class_id])] += 1

for split in ["train", "val", "test"]:

    print(
        split,
        {
            cls: class_counts[(split, cls)]
            for cls in class_map.values()
        }
    )

out = root / "proposed_group_split_simulation.csv"
simulated.to_csv(out, index=False)

print("\nSIMULATION SAVED:", out.resolve())
