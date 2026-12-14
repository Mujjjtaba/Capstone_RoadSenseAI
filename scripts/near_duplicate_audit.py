from pathlib import Path
from PIL import Image
import numpy as np
import cv2
import csv

root = Path("dataset/roadsense_yolo/images")
output = Path("dataset/roadsense_yolo/near_duplicate_candidates.csv")

def perceptual_hash(path):

    image = Image.open(path).convert("L").resize((32, 32))
    pixels = np.asarray(image, dtype=np.float32)

    dct = cv2.dct(pixels)
    low = dct[:8, :8].flatten()

    median = np.median(low[1:])
    bits = low > median

    value = 0

    for bit in bits:
        value = (value << 1) | int(bit)

    return value

def hamming(a, b):
    return (a ^ b).bit_count()

files = []

for split in ["train", "val", "test"]:
    for path in (root / split).glob("*"):
        files.append((split, path))

print("Calculating perceptual hashes...")

records = []

for i, (split, path) in enumerate(files):

    try:
        records.append((split, path.name, perceptual_hash(path)))

    except Exception as error:
        print("ERROR:", path.name, error)

    if (i + 1) % 2000 == 0:
        print("Processed:", i + 1)

print("Comparing images...")

buckets = {}

for split, name, value in records:

    key = value >> 48
    buckets.setdefault(key, []).append((split, name, value))

candidates = []

for key, group in buckets.items():

    for i in range(len(group)):

        for j in range(i + 1, len(group)):

            a = group[i]
            b = group[j]

            distance = hamming(a[2], b[2])

            if distance <= 6:

                candidates.append([
                    a[0], a[1],
                    b[0], b[1],
                    distance
                ])

with output.open("w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Split A", "Image A",
        "Split B", "Image B",
        "Hash Distance"
    ])

    writer.writerows(candidates)

print("\nNEAR-DUPLICATE AUDIT COMPLETED")
print("Images processed:", len(records))
print("Candidate pairs:", len(candidates))
print("Report:", output.resolve())

for item in candidates[:20]:
    print(item)
