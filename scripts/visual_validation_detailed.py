from pathlib import Path
import random
import cv2
from PIL import Image, ImageDraw

p = Path("dataset/roadsense_yolo")
files = list((p / "images/train").glob("*"))

random.seed(100)
chosen = random.sample(files, 6)

sheet = Image.new("RGB", (1600, 1800), "white")
draw = ImageDraw.Draw(sheet)

colors = [(255, 0, 0), (0, 180, 0), (0, 0, 255), (255, 165, 0)]

for i, f in enumerate(chosen):

    im = cv2.imread(str(f))
    h, w = im.shape[:2]

    label = p / "labels/train" / (f.stem + ".txt")

    for line in label.read_text().splitlines():

        if not line.strip():
            continue

        c, x, y, bw, bh = map(float, line.split())

        x1 = int((x - bw / 2) * w)
        y1 = int((y - bh / 2) * h)
        x2 = int((x + bw / 2) * w)
        y2 = int((y + bh / 2) * h)

        cv2.rectangle(im, (x1, y1), (x2, y2), colors[int(c)], 4)

        cv2.putText(
            im,
            ["D00", "D10", "D20", "D40"][int(c)],
            (x1, max(30, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            colors[int(c)],
            2
        )

    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    thumb = Image.fromarray(im)
    thumb.thumbnail((780, 540))

    x = (i % 2) * 800
    y = (i // 2) * 600

    sheet.paste(thumb, (x, y + 35))
    draw.text((x + 10, y + 10), f.name, fill="black")

out = p / "visual_validation_detailed.jpg"
sheet.save(out)

print("Saved:", out.resolve())
