"""Prepare grouped Bangladesh road scenes and independently sourced negative controls."""
import hashlib
import io
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image

from scripts.train_road_scene import ARCHIVES, OUT, ROOT, fingerprint, split_groups


SURFACE_DIR = ROOT / "dataset/road_surface_v1"
CLASSES = ["cracks", "damaged_asphalt", "open_manhole", "pothole", "water_filled_pothole"]


def capture_group(name):
    name = re.sub(r"^(copy[-_ ]of[-_ ])+", "", name.lower())
    timestamp = re.search(r"(20\d{6})[_-](\d{2})(\d{2})\d{2}", name)
    if timestamp:
        date, hour, minute = timestamp.groups()
        return f"camera-{date}-{hour}-{int(minute)//5}"
    whatsapp = re.search(r"(\d{8})-wa(\d+)", name)
    if whatsapp:
        return f"chat-{whatsapp[1]}-{int(whatsapp[2])//15}"
    return Path(name).stem


def main():
    source = ROOT / "dataset/bd-road-surface.zip"
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != "d1ffe96c6abb96ccf1251fd4694ad42bfbfc52604096814a45dae5a6acaffbc0":
            raise ValueError("Unexpected Bangladesh archive")
    controls = json.loads((OUT / "predictions.json").read_text())
    protected = [int(r["phash"],16) for r in controls if r["split"] != "train"]
    for path in (ROOT / "storage/originals").glob("*"):
        if path.suffix.lower() in {".jpg",".png",".jpeg",".webp",".bmp"}:
            with Image.open(path) as image:
                protected.append(fingerprint(image))
    for split in ("train", "calibration", "test"):
        for folder in ("images","labels"):
            (SURFACE_DIR / folder / split).mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(source) as archive:
        data = json.loads(archive.read("train/_annotations.coco.json"))
        annotations = defaultdict(list)
        for a in data["annotations"]:
            annotations[a["image_id"]].append(a)
        for item in data["images"]:
            path = "train/" + item["file_name"]
            with Image.open(io.BytesIO(archive.read(path))) as image:
                phash = fingerprint(image)
            if any((phash ^ p).bit_count() <= 10 for p in protected):
                continue
            rows.append(dict(name=path, id=item["id"], width=item["width"], height=item["height"],
                             group=capture_group(item["extra"]["name"]), phash=hex(phash), label=1, domain="bd"))
        split_groups(rows, None)
        written = defaultdict(list)
        for row in rows:
            split, stem = row["split"], f"bd-{row['id']}"
            out = SURFACE_DIR / "images" / split / (stem + ".jpg")
            out.write_bytes(archive.read(row["name"]))
            labels = []
            for a in annotations[row["id"]]:
                x,y,w,h = a["bbox"]
                width, height = row["width"], row["height"]
                x1,y1,x2,y2 = max(0,x)/width,max(0,y)/height,min(width,x+w)/width,min(height,y+h)/height
                if x2 > x1 and y2 > y1:
                    labels.append(f"{a['category_id']-1} {(x1+x2)/2:.7f} {(y1+y2)/2:.7f} {x2-x1:.7f} {y2-y1:.7f}")
            (SURFACE_DIR / "labels" / split / (stem + ".txt")).write_text("\n".join(labels))
            written[split].append(out)
    for domain, (name, _) in ARCHIVES.items():
        with zipfile.ZipFile(ROOT / "dataset" / name) as archive:
            for row in controls:
                if row["domain"] != domain or row["label"]:
                    continue
                split = row["split"]
                suffix = Path(row["name"]).suffix
                stem = domain + "-" + Path(row["name"]).stem
                out = SURFACE_DIR / "images" / split / (stem + suffix)
                out.write_bytes(archive.read(row["name"]))
                (SURFACE_DIR / "labels" / split / (stem + ".txt")).write_text("")
                written[split].append(out)
    for split, images in written.items():
        (SURFACE_DIR / (split + ".txt")).write_text("".join(p.as_posix()+"\n" for p in images))
    yaml = dict(path=SURFACE_DIR.as_posix(), train="train.txt", val="calibration.txt", test="test.txt", names=CLASSES)
    (SURFACE_DIR / "data.yaml").write_text(json.dumps(yaml))
    (SURFACE_DIR / "groups.json").write_text(json.dumps(rows))
    print({split: len(images) for split, images in written.items()})


if __name__ == "__main__":
    main()
