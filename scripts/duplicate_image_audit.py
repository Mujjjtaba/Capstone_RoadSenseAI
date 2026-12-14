from pathlib import Path
from collections import defaultdict
import hashlib

root = Path("dataset/roadsense_yolo/images")
hash_groups = defaultdict(list)

for split in ["train", "val", "test"]:
    for image in (root / split).glob("*"):
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        hash_groups[digest].append((split, image.name))

duplicates = {
    digest: files
    for digest, files in hash_groups.items()
    if len(files) > 1
}

cross_split = {
    digest: files
    for digest, files in duplicates.items()
    if len(set(split for split, _ in files)) > 1
}

print("TOTAL IMAGES:", sum(1 for s in ["train", "val", "test"] for _ in (root / s).glob("*")))
print("DUPLICATE IMAGE GROUPS:", len(duplicates))
print("DUPLICATES ACROSS SPLITS:", len(cross_split)); print("\nALL DUPLICATE GROUPS:"); [print(files) for files in duplicates.values()]

for files in list(cross_split.values())[:20]:
    print(files)
