from pathlib import Path
from lxml import etree
import csv

DATASET_ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022"
    r"\RDD2022"
)

TARGET_CLASSES = {"D00", "D10", "D20", "D40"}

results = []

for country_dir in sorted(DATASET_ROOT.iterdir()):
    if not country_dir.is_dir():
        continue

    for xml_dir in country_dir.rglob("xmls"):
        if not xml_dir.is_dir():
            continue

        counts = {
            "Target Only": 0,
            "Mixed": 0,
            "Other Only": 0,
            "Empty": 0
        }

        for xml_file in xml_dir.glob("*.xml"):
            root = etree.parse(str(xml_file)).getroot()

            labels = [
                obj.findtext("name", default="").strip()
                for obj in root.findall("object")
            ]

            has_target = any(
                label in TARGET_CLASSES for label in labels
            )

            has_other = any(
                label not in TARGET_CLASSES for label in labels
            )

            if has_target and has_other:
                counts["Mixed"] += 1
            elif has_target:
                counts["Target Only"] += 1
            elif has_other:
                counts["Other Only"] += 1
            else:
                counts["Empty"] += 1

        if sum(counts.values()) > 0:
            results.append({
                "Country": country_dir.name,
                **counts,
                "Total": sum(counts.values())
            })

output = Path(
    "dataset_audit/reports/mixed_annotation_audit.csv"
)

with output.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nMIXED ANNOTATION AUDIT")
for row in results:
    print(row)

print(f"\nReport saved at: {output.resolve()}")
