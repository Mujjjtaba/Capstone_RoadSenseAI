"""Prepare annotated previews of mixed RDD2022 scenes omitted by the four-class converter."""
import argparse
import csv
import io
import json
import math
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree

from PIL import Image, ImageDraw

from scripts.prepare_pothole_adaptation import NAMES

TARGETS = set(NAMES.values())


def preview(source, xml, destination):
    with Image.open(io.BytesIO(source)) as opened:
        image = opened.convert("RGB")
    width, height = image.size
    if (width, height) != (int(xml.findtext("size/width")), int(xml.findtext("size/height"))):
        raise ValueError(f"Dimension mismatch for {destination.name}")
    image.thumbnail((1200, 900))
    sx, sy = image.width / width, image.height / height
    drawing = ImageDraw.Draw(image)
    for obj in xml.findall("object"):
        label = obj.findtext("name", "").strip()
        x1, y1, x2, y2 = (float(obj.findtext(f"bndbox/{field}")) for field in ("xmin", "ymin", "xmax", "ymax"))
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid {label} box for {destination.name}")
        bounds = (int(x1*sx), int(y1*sy), math.ceil(x2*sx), math.ceil(y2*sy))
        color = "#ff5040" if label == "D40" else ("#59e8ff" if label in TARGETS else "#ffcf52")
        drawing.rectangle(bounds, outline=color, width=2)
        drawing.text((bounds[0], max(0, bounds[1] - 13)), label, fill=color, stroke_width=1, stroke_fill="black")
    image.save(destination, quality=90)


def build(archives, output):
    sources = sorted(archives.glob("*.zip"))
    if not sources:
        raise FileNotFoundError(f"No RDD country archives under {archives}")
    if output.exists():
        raise FileExistsError(output)
    rows, totals = [], Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "review"
        visuals = stage / "previews"
        visuals.mkdir(parents=True)
        for archive in sources:
            with zipfile.ZipFile(archive) as zipped:
                members = [PurePosixPath(p) for p in zipped.namelist()]
                images = {(p.parent, p.stem): p for p in members
                          if p.parent.name == "images" and p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
                for xml_path in sorted(p for p in members if p.parts[-4:-1] == ("train", "annotations", "xmls")
                                       and p.suffix.lower() == ".xml"):
                    xml = ElementTree.fromstring(zipped.read(xml_path.as_posix()))
                    labels = Counter(obj.findtext("name", "").strip() for obj in xml.findall("object"))
                    if not labels["D40"] or not (labels.keys() - TARGETS):
                        continue
                    original = images[xml_path.parents[2] / "images", xml_path.stem]
                    photo = visuals / f"{archive.stem}_{xml_path.stem}.jpg"
                    if photo.exists():
                        raise ValueError(f"Repeated review identifier: {photo.name}")
                    preview(zipped.read(original.as_posix()), xml, photo)
                    rows.append({"country": archive.stem, "source_archive": archive.name,
                                 "source_xml": xml_path.as_posix(), "source_image": original.as_posix(),
                                 "preview": photo.relative_to(stage).as_posix(), "potholes": labels["D40"],
                                 "labels": json.dumps(dict(sorted(labels.items()))), "decision": "", "notes": ""})
                    totals[archive.stem] += labels["D40"]
        if not rows:
            raise ValueError("No mixed pothole annotations found")
        with (stage / "review.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        summary = {"scenes": len(rows), "potholes": sum(totals.values()), "potholes_by_country": dict(totals)}
        (stage / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        stage.rename(output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True, help="Directory containing the RDD2022 country ZIPs")
    parser.add_argument("--output", type=Path, default=Path("dataset/mixed_pothole_review_v1"))
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))
