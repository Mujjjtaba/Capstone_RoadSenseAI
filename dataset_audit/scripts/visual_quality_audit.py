
from pathlib import Path
from collections import Counter
from lxml import etree
from PIL import Image, ImageDraw, ImageFont, ImageOps
import pandas as pd
import random

# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

DATASET_ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022\RDD2022"
)

PROJECT_ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RoadSenseAI"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "dataset_audit"
    / "reports"
    / "visual_samples"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

SAMPLES_PER_COUNTRY = 6
POSITIVE_SAMPLES = 4
NEGATIVE_SAMPLES = 2

RANDOM_SEED = 42

TILE_WIDTH = 640
TILE_HEIGHT = 440

random.seed(RANDOM_SEED)


# --------------------------------------------------
# IMAGE AND ANNOTATION DISCOVERY
# --------------------------------------------------

def find_images(folder):

    image_map = {}

    for path in folder.rglob("*"):

        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            image_map[path.stem.lower()] = path

    return image_map


def read_annotation(xml_path):

    tree = etree.parse(str(xml_path))
    root = tree.getroot()

    objects = []

    for obj in root.findall("object"):

        class_name = obj.findtext("name", default="UNKNOWN").strip()
        box = obj.find("bndbox")

        if box is None:
            objects.append({
                "class": class_name,
                "box": None,
                "truncated": obj.findtext("truncated", default="0")
            })
            continue

        coordinates = [
            float(box.findtext("xmin")),
            float(box.findtext("ymin")),
            float(box.findtext("xmax")),
            float(box.findtext("ymax"))
        ]

        objects.append({
            "class": class_name,
            "box": coordinates,
            "truncated": obj.findtext("truncated", default="0")
        })

    return objects


# --------------------------------------------------
# DRAW ANNOTATIONS
# --------------------------------------------------

def draw_annotations(image, objects):

    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)

    for index, obj in enumerate(objects, start=1):

        class_name = obj["class"]
        coordinates = obj["box"]

        if coordinates is None:
            continue

        xmin, ymin, xmax, ymax = coordinates

        if xmax <= xmin or ymax <= ymin:

            x = int(xmin)
            y = int(ymin)

            draw.line(
                (x - 8, y, x + 8, y),
                fill="red",
                width=3
            )

            draw.line(
                (x, y - 8, x, y + 8),
                fill="red",
                width=3
            )

            label = f"INVALID: {class_name}"

            draw.text(
                (max(0, x + 8), max(0, y - 18)),
                label,
                fill="red",
                stroke_width=2,
                stroke_fill="white"
            )

            continue

        draw.rectangle(
            (xmin, ymin, xmax, ymax),
            outline="lime",
            width=3
        )

        label = f"{index}: {class_name}"

        if obj["truncated"] == "1":
            label += " [TRUNCATED]"

        draw.text(
            (max(0, int(xmin)), max(0, int(ymin) - 18)),
            label,
            fill="lime",
            stroke_width=2,
            stroke_fill="black"
        )

    return image


# --------------------------------------------------
# CREATE IMAGE TILES
# --------------------------------------------------

def create_tile(image_path, country, objects, sample_type):

    with Image.open(image_path) as original:
        image = original.convert("RGB")

    image = draw_annotations(image, objects)

    image.thumbnail((TILE_WIDTH - 20, TILE_HEIGHT - 65))

    tile = Image.new(
        "RGB",
        (TILE_WIDTH, TILE_HEIGHT),
        "white"
    )

    draw = ImageDraw.Draw(tile)

    title = f"{country} | {sample_type}"

    draw.text(
        (10, 8),
        title,
        fill="black"
    )

    details = (
        f"{image_path.name} | "
        f"Objects: {len(objects)}"
    )

    draw.text(
        (10, 27),
        details,
        fill="black"
    )

    x = (TILE_WIDTH - image.width) // 2
    y = 55 + (TILE_HEIGHT - 65 - image.height) // 2

    tile.paste(image, (x, y))

    return tile


# --------------------------------------------------
# COUNTRY-WISE VISUAL AUDIT
# --------------------------------------------------

def audit_country(country_folder):

    country = country_folder.name
    country_path = country_folder / country

    train_path = country_path / "train"

    image_folder = train_path / "images"
    annotation_folder = train_path / "annotations"

    if not image_folder.exists() or not annotation_folder.exists():

        print(f"Skipping {country}: training folders unavailable.")
        return [], []

    image_map = find_images(image_folder)

    xml_files = list(annotation_folder.rglob("*.xml"))

    positive_records = []
    negative_records = []

    for xml_path in xml_files:

        image_path = image_map.get(xml_path.stem.lower())

        if image_path is None:
            continue

        try:
            objects = read_annotation(xml_path)

        except Exception as error:
            print(f"XML error: {xml_path.name}: {error}")
            continue

        record = {
            "image": image_path,
            "xml": xml_path,
            "objects": objects
        }

        if len(objects) > 0:
            positive_records.append(record)
        else:
            negative_records.append(record)

    selected_positive = random.sample(
        positive_records,
        min(POSITIVE_SAMPLES, len(positive_records))
    )

    selected_negative = random.sample(
        negative_records,
        min(NEGATIVE_SAMPLES, len(negative_records))
    )

    selected = []

    for record in selected_positive:
        selected.append((record, "WITH DAMAGE"))

    for record in selected_negative:
        selected.append((record, "EMPTY ANNOTATION"))

    tiles = []
    manifest = []

    country_output = OUTPUT_DIR / country
    country_output.mkdir(parents=True, exist_ok=True)

    for index, (record, sample_type) in enumerate(selected, start=1):

        tile = create_tile(
            record["image"],
            country,
            record["objects"],
            sample_type
        )

        tiles.append(tile)

        # Save individual annotated image
        individual_path = (
            country_output
            / f"sample_{index:02d}_{record['image'].name}"
        )

        with Image.open(record["image"]) as original:
            overlay = draw_annotations(
                original,
                record["objects"]
            )

        overlay.save(individual_path)

        class_counts = Counter(
            obj["class"] for obj in record["objects"]
        )

        manifest.append({
            "Country": country,
            "Image": record["image"].name,
            "Sample Type": sample_type,
            "Object Count": len(record["objects"]),
            "Classes": ", ".join(
                f"{name}: {count}"
                for name, count in sorted(class_counts.items())
            ),
            "XML Path": str(record["xml"]),
            "Overlay Path": str(individual_path)
        })

    # Create country contact sheet
    columns = 2
    rows = (len(tiles) + columns - 1) // columns

    sheet = Image.new(
        "RGB",
        (columns * TILE_WIDTH, rows * TILE_HEIGHT),
        "#dddddd"
    )

    for index, tile in enumerate(tiles):

        x = (index % columns) * TILE_WIDTH
        y = (index // columns) * TILE_HEIGHT

        sheet.paste(tile, (x, y))

    sheet_path = OUTPUT_DIR / f"{country}_contact_sheet.jpg"

    sheet.save(sheet_path, quality=95)

    print(f"\n{country}")
    print(f"Positive samples: {len(selected_positive)}")
    print(f"Empty samples: {len(selected_negative)}")
    print(f"Contact sheet: {sheet_path}")

    return tiles, manifest


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    all_manifest = []
    country_sheets = []

    country_folders = sorted(
        folder
        for folder in DATASET_ROOT.iterdir()
        if folder.is_dir()
    )

    for country_folder in country_folders:

        tiles, manifest = audit_country(country_folder)

        all_manifest.extend(manifest)

        if tiles:
            country_sheets.append(
                (country_folder.name, tiles)
            )

    # Save sample manifest
    manifest_path = OUTPUT_DIR / "visual_audit_manifest.csv"

    pd.DataFrame(all_manifest).to_csv(
        manifest_path,
        index=False
    )

    # Create combined overview
    overview_tiles = []

    for country, tiles in country_sheets:

        if tiles:
            overview_tiles.append(tiles[0])

    columns = 2
    rows = (len(overview_tiles) + columns - 1) // columns

    overview = Image.new(
        "RGB",
        (columns * TILE_WIDTH, rows * TILE_HEIGHT),
        "#dddddd"
    )

    for index, tile in enumerate(overview_tiles):

        x = (index % columns) * TILE_WIDTH
        y = (index // columns) * TILE_HEIGHT

        overview.paste(tile, (x, y))

    overview_path = OUTPUT_DIR / "all_countries_overview.jpg"

    overview.save(overview_path, quality=95)

    print("\n====================================")
    print("VISUAL QUALITY AUDIT COMPLETED")
    print("====================================")

    print("Total samples:", len(all_manifest))
    print("Country contact sheets:", len(country_sheets))
    print("Manifest:", manifest_path)
    print("Combined overview:", overview_path)
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
