from pathlib import Path
from collections import Counter
import pandas as pd
import networkx as nx

root = Path("dataset/roadsense_yolo")

df = pd.read_csv(root / "geometric_duplicate_audit.csv")

strict = df[
    (df["Geometric Inliers"] >= 100) &
    (df["Inlier Ratio"] >= 0.80)
].copy()

graph = nx.Graph()

for row in strict.itertuples(index=False):

    a = (row[0], row[1])
    b = (row[2], row[3])

    graph.add_edge(a, b)

def get_country(name):

    if name.startswith("China_Drone_"):
        return "China_Drone"

    if name.startswith("China_MotorBike_"):
        return "China_MotorBike"

    if name.startswith("United_States_"):
        return "United_States"

    return name.split("_")[0]

components = list(nx.connected_components(graph))

records = []

for number, group in enumerate(components, 1):

    splits = sorted(set(split for split, name in group))
    countries = sorted(set(get_country(name) for split, name in group))

    for split, name in group:

        records.append({
            "Group ID": number,
            "Split": split,
            "Image": name,
            "Country": get_country(name),
            "Group Size": len(group),
            "Splits In Group": ", ".join(splits),
            "Countries In Group": ", ".join(countries),
            "Cross Split": len(splits) > 1
        })

report = pd.DataFrame(records)

out = root / "similarity_group_membership.csv"
report.to_csv(out, index=False)

print("\nGROUP SUMMARY")
print("Strict pairs:", len(strict))
print("Connected groups:", len(components))
print("Images involved:", len(report))
print("Groups crossing splits:", report.groupby("Group ID")["Cross Split"].first().sum())
print("Images in cross-split groups:", report[report["Cross Split"]].shape[0])

print("\nGROUP SIZE DISTRIBUTION")
print(Counter(len(g) for g in components))

print("\nCROSS-SPLIT IMAGES BY COUNTRY")
print(
    report[report["Cross Split"]]
    .groupby("Country")
    .size()
    .sort_values(ascending=False)
    .to_string()
)

print("\nCROSS-SPLIT GROUPS BY SPLIT COMBINATION")
cross = report[report["Cross Split"]].drop_duplicates("Group ID")

print(
    cross.groupby("Splits In Group")
    .size()
    .to_string()
)

print("\nGROUPS CONTAINING MULTIPLE COUNTRIES")
multi = report[
    report["Countries In Group"].str.contains(",")
].drop_duplicates("Group ID")

print("Count:", len(multi))

if len(multi):
    print(
        multi[["Group ID", "Group Size", "Countries In Group"]]
        .to_string(index=False)
    )

print("\nSAVED:", out.resolve())
