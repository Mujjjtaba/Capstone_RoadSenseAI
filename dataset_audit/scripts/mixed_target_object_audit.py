from pathlib import Path
from lxml import etree
from collections import defaultdict
import csv

DATASET_ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022"
    r"\RDD2022"
)

TARGET_CLASSES = {"D00", "D10", "D20", "D40"}

results = defaultdict(lambda: {
    "Target Only Images": 0,
    "Mixed Images": 0,
    "Target Objects In Target Only": 0,
    "Target Objects In Mixed": 0
})

for country_dir in sorted(DATASET_ROOT.iterdir()):
    if not country_dir.is_dir():
        continue

    for xml_dir in country_dir.rglob("xmls"):
        for xml_file in xml_dir.glob("*.xml"):
            root = etree.parse(str(xml_file)).getroot()

            labels = [
                obj.findtext("name", default="").strip()
                for obj in root.findall("object")
            ]

            target_count = sum(
                label in TARGET_CLASSES for label in labels
            )

            other_count = sum(
                label not in TARGET_CLASSES for label in labels
            )

            if target_count == 0:
                continue

            country = country_dir.name

            if other_count > 0:
                results[country]["Mixed Images"] += 1
                results[country]["Target Objects In Mixed"] += target_count
            else:
                results[country]["Target Only Images"] += 1
                results[country]["Target Objects In Target Only"] += target_count

output = Path(
    "dataset_audit/reports/mixed_target_object_audit.csv"
)

fieldnames = [
    "Country",
    "Target Only Images",
    "Mixed Images",
    "Target Objects In Target Only",
    "Target Objects In Mixed"
]

with output.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()

    for country, values in sorted(results.items()):
        writer.writerow({
            "Country": country,
            **values
        })

print("\nTARGET OBJECTS IN MIXED IMAGES")
for country, values in sorted(results.items()):
    print(country, dict(values))

print(f"\nReport saved at: {output.resolve()}")
