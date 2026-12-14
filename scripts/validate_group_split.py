from pathlib import Path
import pandas as pd

root = Path("dataset/roadsense_yolo")

manifest = pd.read_csv(
    root / "proposed_group_split_simulation.csv"
)

groups = pd.read_csv(
    root / "similarity_group_membership.csv"
)

merged = groups.merge(
    manifest[["Prepared Image", "Proposed Split"]],
    left_on="Image",
    right_on="Prepared Image",
    how="left",
    validate="many_to_one"
)

print("SIMILARITY GROUP VALIDATION")

print("Groups:", groups["Group ID"].nunique())
print("Group image records:", len(groups))
print("Images without proposed split:", merged["Proposed Split"].isna().sum())

split_counts = merged.groupby("Group ID")["Proposed Split"].nunique()

violations = split_counts[split_counts > 1]

print("Groups crossing proposed splits:", len(violations))

if len(violations):
    print("\nVIOLATING GROUPS:")
    print(violations.to_string())
else:
    print("PASS: Every similarity group stays within one proposed split.")

print("\nPROPOSED IMAGE COUNTS")
print(
    manifest["Proposed Split"]
    .value_counts()
    .reindex(["train", "val", "test"])
    .to_string()
)

print("\nDUPLICATE IMAGE NAMES:", manifest["Prepared Image"].duplicated().sum())
print("TOTAL MANIFEST IMAGES:", len(manifest))
