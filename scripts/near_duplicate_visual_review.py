from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw

root = Path("dataset/roadsense_yolo")
data = pd.read_csv(root / "near_duplicate_candidates.csv")

cross = data[
    (data["Split A"] != data["Split B"]) &
    (data["Hash Distance"] == 0)
].head(8)

tile_w = 700
tile_h = 250

sheet = Image.new("RGB", (tile_w * 2, tile_h * 4), "white")
draw = ImageDraw.Draw(sheet)

for i, row in enumerate(cross.itertuples(index=False)):

    split_a, name_a, split_b, name_b, distance = row

    path_a = root / "images" / split_a / name_a
    path_b = root / "images" / split_b / name_b

    img_a = Image.open(path_a).convert("RGB")
    img_b = Image.open(path_b).convert("RGB")

    img_a.thumbnail((335, 195))
    img_b.thumbnail((335, 195))

    col = i % 2
    row_num = i // 2

    x = col * tile_w
    y = row_num * tile_h

    draw.text(
        (x + 5, y + 5),
        f"{split_a}: {name_a}",
        fill="black"
    )

    draw.text(
        (x + 355, y + 5),
        f"{split_b}: {name_b}",
        fill="black"
    )

    sheet.paste(img_a, (x + 5, y + 35))
    sheet.paste(img_b, (x + 355, y + 35))

out = root / "near_duplicate_visual_review.jpg"
sheet.save(out)

print("PAIRS REVIEWED:", len(cross))
print("Saved:", out.resolve())
