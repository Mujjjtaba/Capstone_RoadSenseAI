from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw

root = Path("dataset/roadsense_yolo")
df = pd.read_csv(root / "geometric_duplicate_audit.csv")

def country(name):
    if name.startswith("China_Drone_"):
        return "China_Drone"
    if name.startswith("China_MotorBike_"):
        return "China_MotorBike"
    if name.startswith("United_States_"):
        return "United_States"
    return name.split("_")[0]

df["Country"] = df["Image A"].apply(country)

strict = df[
    (df["Geometric Inliers"] >= 100) &
    (df["Inlier Ratio"] >= 0.80)
].copy()

selected = (
    strict.sort_values("Geometric Inliers", ascending=False)
    .groupby("Country")
    .head(2)
)

print("SELECTED PAIRS:", len(selected))
print(selected[[
    "Country", "Image A", "Image B",
    "Geometric Inliers", "Inlier Ratio"
]].to_string(index=False))

tile_w = 600
tile_h = 210

sheet = Image.new(
    "RGB",
    (tile_w * 2, tile_h * len(selected)),
    "white"
)

draw = ImageDraw.Draw(sheet)

for i, row in enumerate(selected.itertuples(index=False)):

    y = i * tile_h

    for j, (split, name) in enumerate([
        (row[0], row[1]),
        (row[2], row[3])
    ]):

        path = root / "images" / split / name

        img = Image.open(path).convert("RGB")
        img.thumbnail((280, 170))

        x = j * tile_w

        draw.text(
            (x + 5, y + 5),
            f"{split}: {name}",
            fill="black"
        )

        sheet.paste(img, (x + 5, y + 30))

    draw.text(
        (5, y + 185),
        f"{row[4]} | Inliers: {row[6]} | Ratio: {row[7]}",
        fill="black"
    )

out = root / "strong_geometric_pairs_review.jpg"
sheet.save(out)

print("\nSaved:", out.resolve())
