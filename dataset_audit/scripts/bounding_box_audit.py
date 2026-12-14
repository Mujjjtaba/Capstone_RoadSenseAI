
from pathlib import Path
from collections import Counter
from lxml import etree
from PIL import Image
import pandas as pd

DATASET_ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022\RDD2022"
)

PROJECT_ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RoadSenseAI"
)

REPORT_DIR = PROJECT_ROOT / "dataset_audit" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_image_map(folder):

    image_map = {}

    for image_path in folder.rglob("*"):

        if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
            image_map[image_path.stem.lower()] = image_path

    return image_map


def get_xml_files(folder):

    return list(folder.rglob("*.xml")) if folder.exists() else []


def audit_bounding_boxes():

    results = []
    error_records = []
    dimension_records = []

    total_objects = 0
    valid_boxes = 0
    invalid_boxes = 0
    unreadable_images = 0
    dimension_mismatches = 0

    for country_folder in sorted(DATASET_ROOT.iterdir()):

        if not country_folder.is_dir():
            continue

        country = country_folder.name
        country_path = country_folder / country

        for split_folder in sorted(country_path.iterdir()):

            if not split_folder.is_dir():
                continue

            image_folder = split_folder / "images"
            annotation_folder = split_folder / "annotations"

            if not image_folder.exists() or not annotation_folder.exists():
                continue

            image_map = get_image_map(image_folder)
            xml_files = get_xml_files(annotation_folder)

            for xml_path in xml_files:

                image_path = image_map.get(xml_path.stem.lower())

                if image_path is None:
                    continue

                try:

                    with Image.open(image_path) as image:
                        image_width, image_height = image.size
                        image.verify()

                except Exception as error:

                    unreadable_images += 1

                    error_records.append({
                        "Country": country,
                        "Image": image_path.name,
                        "Error": str(error)
                    })

                    continue

                try:

                    tree = etree.parse(str(xml_path))
                    root = tree.getroot()

                    xml_width = int(float(root.findtext("size/width")))
                    xml_height = int(float(root.findtext("size/height")))

                    if (xml_width, xml_height) != (image_width, image_height):

                        dimension_mismatches += 1

                        dimension_records.append({
                            "Country": country,
                            "Image": image_path.name,
                            "Image Width": image_width,
                            "Image Height": image_height,
                            "XML Width": xml_width,
                            "XML Height": xml_height
                        })

                    for obj in root.findall("object"):

                        total_objects += 1

                        class_name = obj.findtext("name", default="UNKNOWN")

                        box = obj.find("bndbox")

                        if box is None:
                            invalid_boxes += 1
                            continue

                        xmin = float(box.findtext("xmin"))
                        ymin = float(box.findtext("ymin"))
                        xmax = float(box.findtext("xmax"))
                        ymax = float(box.findtext("ymax"))

                        is_valid = (
                            xmin >= 0
                            and ymin >= 0
                            and xmax <= image_width
                            and ymax <= image_height
                            and xmax > xmin
                            and ymax > ymin
                        )

                        if is_valid:
                            valid_boxes += 1
                        else:
                            invalid_boxes += 1

                            results.append({
                                "Country": country,
                                "Image": image_path.name,
                                "Class": class_name,
                                "xmin": xmin,
                                "ymin": ymin,
                                "xmax": xmax,
                                "ymax": ymax,
                                "Image Width": image_width,
                                "Image Height": image_height
                            })

                except Exception as error:

                    error_records.append({
                        "Country": country,
                        "Image": image_path.name,
                        "Error": str(error)
                    })

    pd.DataFrame(results).to_csv(
        REPORT_DIR / "invalid_bounding_boxes.csv",
        index=False
    )

    pd.DataFrame(error_records).to_csv(
        REPORT_DIR / "image_xml_errors.csv",
        index=False
    )

    pd.DataFrame(dimension_records).to_csv(
        REPORT_DIR / "image_dimension_mismatches.csv",
        index=False
    )

    print("\n========== BOUNDING BOX AUDIT ==========")

    print("Total objects:", total_objects)
    print("Valid boxes:", valid_boxes)
    print("Invalid boxes:", invalid_boxes)
    print("Unreadable images:", unreadable_images)
    print("Image/XML dimension mismatches:", dimension_mismatches)

    print("\nReports saved in:")
    print(REPORT_DIR)


if __name__ == "__main__":
    audit_bounding_boxes()
