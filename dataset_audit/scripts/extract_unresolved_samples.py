from pathlib import Path
from lxml import etree
import shutil

ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022\RDD2022"
)

OUT = Path("dataset_audit/reports/original_unresolved_samples")
OUT.mkdir(parents=True, exist_ok=True)

TARGETS = {"Block crack", "D0w0"}

found = {label: 0 for label in TARGETS}

for country_dir in ROOT.iterdir():
    if not country_dir.is_dir():
        continue

    for xml_dir in country_dir.rglob("xmls"):
        image_dir = xml_dir.parent.parent / "images"

        for xml_file in xml_dir.glob("*.xml"):
            root = etree.parse(str(xml_file)).getroot()

            labels = {
                obj.findtext("name", default="").strip()
                for obj in root.findall("object")
            }

            for label in TARGETS:
                if label not in labels or found[label] >= 10:
                    continue

                image_path = image_dir / (xml_file.stem + ".jpg")

                if not image_path.exists():
                    continue

                destination = OUT / (
                    f"{label.replace(' ', '_')}_{country_dir.name}_{xml_file.stem}"
                )

                shutil.copy2(image_path, destination.with_suffix(".jpg"))
                shutil.copy2(xml_file, destination.with_suffix(".xml"))

                found[label] += 1

print("Original samples extracted:")
for label, count in found.items():
    print(label, count)

print("Folder:", OUT.resolve())
