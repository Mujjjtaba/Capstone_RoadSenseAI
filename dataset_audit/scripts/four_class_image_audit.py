from pathlib import Path
from lxml import etree
import csv

DATASET_ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022\RDD2022"
)

TARGET_CLASSES = {"D00", "D10", "D20", "D40"}
OUTPUT_FILE = Path("dataset_audit/reports/four_class_image_counts.csv")

results = []

for country_dir in sorted(DATASET_ROOT.iterdir()):
    if not country_dir.is_dir():
        continue

    xml_dirs = list(country_dir.rglob("xmls"))

    for xml_dir in xml_dirs:
        if not xml_dir.is_dir():
            continue

        xml_files = list(xml_dir.glob("*.xml"))
        if not xml_files:
            continue

        positive_images = 0
        target_objects = 0
        other_only_images = 0

        for xml_file in xml_files:
            root = etree.parse(str(xml_file)).getroot()
            labels = [
                obj.findtext("name", default="").strip()
                for obj in root.findall("object")
            ]

            target_count = sum(label in TARGET_CLASSES for label in labels)

            if target_count > 0:
                positive_images += 1
                target_objects += target_count
            elif labels:
                other_only_images += 1

        results.append({
            "Country": country_dir.name,
            "Annotated Images": len(xml_files),
            "Images With Target Classes": positive_images,
            "Images With Only Other Classes": other_only_images,
            "Target Objects": target_objects
        })

with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nFOUR-CLASS IMAGE AUDIT")
for row in results:
    print(row)

print(f"\nReport saved at: {OUTPUT_FILE.resolve()}")
