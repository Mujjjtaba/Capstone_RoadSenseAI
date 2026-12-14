from pathlib import Path
from lxml import etree
import csv

ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022\RDD2022"
)

OUTPUT = Path("dataset_audit/reports/clean_dataset_preparation_audit.csv")

TARGETS = {"D00", "D10", "D20", "D40"}

results = []

for country_dir in sorted(ROOT.iterdir()):
    if not country_dir.is_dir():
        continue

    counts = {
        "Target Only": 0,
        "Empty": 0,
        "Mixed Excluded": 0,
        "Other Only Excluded": 0,
        "Missing Images": 0,
        "Eligible Image Bytes": 0
    }

    for xml_dir in country_dir.rglob("xmls"):
        image_dir = xml_dir.parent.parent / "images"

        for xml_file in xml_dir.glob("*.xml"):
            root = etree.parse(str(xml_file)).getroot()

            labels = [
                obj.findtext("name", default="").strip()
                for obj in root.findall("object")
            ]

            has_target = any(label in TARGETS for label in labels)
            has_other = any(label not in TARGETS for label in labels)

            if has_target and has_other:
                counts["Mixed Excluded"] += 1
                continue

            if not has_target and has_other:
                counts["Other Only Excluded"] += 1
                continue

            category = "Target Only" if has_target else "Empty"

            image_path = None

            for extension in [".jpg", ".jpeg", ".png"]:
                candidate = image_dir / (xml_file.stem + extension)
                if candidate.is_file():
                    image_path = candidate
                    break

            if image_path is None:
                counts["Missing Images"] += 1
                continue

            counts[category] += 1
            counts["Eligible Image Bytes"] += image_path.stat().st_size

    results.append({
        "Country": country_dir.name,
        **counts,
        "Eligible Images": counts["Target Only"] + counts["Empty"]
    })

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nCLEAN DATASET PREPARATION AUDIT")

for row in results:
    print(row)

total_images = sum(row["Eligible Images"] for row in results)
total_bytes = sum(row["Eligible Image Bytes"] for row in results)

print("\nTOTAL ELIGIBLE IMAGES:", total_images)
print("IMAGE STORAGE REQUIRED:", round(total_bytes / (1024**3), 2), "GB")
print("MISSING ELIGIBLE IMAGES:", sum(row["Missing Images"] for row in results))
print("REPORT:", OUTPUT.resolve())
