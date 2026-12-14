
from pathlib import Path
from collections import Counter
from lxml import etree
import pandas as pd

# Dataset location
DATASET_ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022\RDD2022"
)

# Project location
PROJECT_ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RoadSenseAI"
)

# Report directory
REPORT_DIR = PROJECT_ROOT / "dataset_audit" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_files(folder, extensions):

    if not folder.exists():
        return []

    return [
        file
        for file in folder.rglob("*")
        if file.is_file() and file.suffix.lower() in extensions
    ]


def inspect_annotation(xml_path):

    result = {
        "valid": False,
        "object_count": 0,
        "classes": [],
        "error": ""
    }

    try:
        tree = etree.parse(str(xml_path))
        root = tree.getroot()

        objects = root.findall("object")

        result["valid"] = True
        result["object_count"] = len(objects)

        for obj in objects:

            name = obj.findtext("name")

            if name:
                result["classes"].append(name.strip())

    except Exception as error:
        result["error"] = str(error)

    return result


def audit_annotations():

    integrity_results = []
    class_counter = Counter()
    error_records = []

    total_images = 0
    total_xml = 0
    total_empty = 0
    total_objects = 0

    for country_folder in sorted(DATASET_ROOT.iterdir()):

        if not country_folder.is_dir():
            continue

        country = country_folder.name
        country_path = country_folder / country

        for split_folder in sorted(country_path.iterdir()):

            if not split_folder.is_dir():
                continue

            split = split_folder.name

            image_folder = split_folder / "images"
            annotation_folder = split_folder / "annotations"

            if not image_folder.exists() or not annotation_folder.exists():
                continue

            images = get_files(image_folder, IMAGE_EXTENSIONS)
            xml_files = get_files(annotation_folder, {".xml"})

            image_map = {
                image.stem.lower(): image
                for image in images
            }

            xml_map = {
                xml.stem.lower(): xml
                for xml in xml_files
            }

            missing_xml = sorted(set(image_map) - set(xml_map))
            missing_images = sorted(set(xml_map) - set(image_map))

            duplicate_images = len(images) - len(image_map)
            duplicate_xml = len(xml_files) - len(xml_map)

            total_images += len(images)
            total_xml += len(xml_files)

            for xml_path in xml_files:

                annotation = inspect_annotation(xml_path)

                if not annotation["valid"]:

                    error_records.append({
                        "Country": country,
                        "Split": split,
                        "XML File": xml_path.name,
                        "Error": annotation["error"]
                    })

                    continue

                object_count = annotation["object_count"]

                total_objects += object_count

                if object_count == 0:
                    total_empty += 1

                for class_name in annotation["classes"]:
                    class_counter[class_name] += 1

            integrity_results.append({

                "Country": country,
                "Split": split,
                "Images": len(images),
                "XML Files": len(xml_files),
                "Missing XML": len(missing_xml),
                "Missing Images": len(missing_images),
                "Duplicate Images": duplicate_images,
                "Duplicate XML": duplicate_xml

            })

            print("\n====================================")
            print(f"COUNTRY: {country}")
            print(f"SPLIT: {split}")
            print("====================================")

            print(f"Images: {len(images)}")
            print(f"XML files: {len(xml_files)}")
            print(f"Missing XML: {len(missing_xml)}")
            print(f"Missing images: {len(missing_images)}")
            print(f"Duplicate images: {duplicate_images}")
            print(f"Duplicate XML: {duplicate_xml}")

    integrity_report = pd.DataFrame(integrity_results)

    integrity_report.to_csv(
        REPORT_DIR / "annotation_integrity_report.csv",
        index=False
    )

    class_report = pd.DataFrame(
        class_counter.items(),
        columns=["Class", "Object Count"]
    )

    class_report = class_report.sort_values(
        "Object Count",
        ascending=False
    )

    class_report.to_csv(
        REPORT_DIR / "class_distribution.csv",
        index=False
    )

    error_report = pd.DataFrame(error_records)

    error_report.to_csv(
        REPORT_DIR / "invalid_xml_report.csv",
        index=False
    )

    print("\n====================================")
    print("ANNOTATION INTEGRITY AUDIT SUMMARY")
    print("====================================")

    print(f"Total images: {total_images}")
    print(f"Total XML files: {total_xml}")
    print(f"Total valid XML objects: {total_objects}")
    print(f"Empty annotations: {total_empty}")
    print(f"Invalid XML files: {len(error_records)}")

    print("\nCLASS DISTRIBUTION:")
    print(class_report.to_string(index=False))

    print("\nReports saved in:")
    print(REPORT_DIR)


if __name__ == "__main__":
    audit_annotations()
