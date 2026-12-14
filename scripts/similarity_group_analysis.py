import pandas as pd
import networkx as nx
from pathlib import Path

root = Path("dataset/roadsense_yolo")

df = pd.read_csv(root / "geometric_duplicate_audit.csv")

strict = df[
    (df["Geometric Inliers"] >= 100) &
    (df["Inlier Ratio"] >= 0.80)
]

graph = nx.Graph()

for row in strict.itertuples(index=False):

    a = (row[0], row[1])
    b = (row[2], row[3])

    graph.add_edge(a, b)

groups = list(nx.connected_components(graph))

print("STRICT PAIRS:", len(strict))
print("CONNECTED GROUPS:", len(groups))
print("IMAGES INVOLVED:", graph.number_of_nodes())
print("LARGEST GROUP:", max(map(len, groups), default=0))

print("\nLARGEST 20 GROUPS:")

for group in sorted(groups, key=len, reverse=True)[:20]:

    print("\nGroup size:", len(group))

    for split, name in sorted(group):
        print(split, name)
