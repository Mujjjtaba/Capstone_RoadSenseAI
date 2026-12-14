from pathlib import Path
import cv2
import numpy as np

p = Path("dataset/roadsense_yolo")
name = "United_States_United_States_001623.jpg"

img = cv2.imread(str(p / "images/train" / name))

labels = [
    p / "labels/train/United_States_United_States_001623.txt",
    p / "labels/train/United_States_United_States_003917.txt"
]

panels = []

for label in labels:

    im = img.copy()
    h, w = im.shape[:2]

    for line in label.read_text().splitlines():

        c, x, y, bw, bh = map(float, line.split())

        x1 = int((x - bw/2) * w)
        y1 = int((y - bh/2) * h)
        x2 = int((x + bw/2) * w)
        y2 = int((y + bh/2) * h)

        cv2.rectangle(im, (x1,y1), (x2,y2), (0,255,0), 3)
        cv2.putText(im, ["D00","D10","D20","D40"][int(c)],
                    (x1,max(25,y1-8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    panels.append(im)

comparison = np.hstack(panels)

out = p / "duplicate_annotation_comparison.jpg"
cv2.imwrite(str(out), comparison)

print("Saved:", out.resolve())
