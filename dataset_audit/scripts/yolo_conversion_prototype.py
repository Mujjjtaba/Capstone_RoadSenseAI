from pathlib import Path
from lxml import etree
import csv

DATASET_ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022\RDD2022"
)

OUTPUT_DIR = Path("dataset_audit/reports/yolo_conversion_prototype")

CLASS_MAP = {
    "D00": 0,
    "D10": 1,
    "D20": 2,
    "D40": 3
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

selected = {}
for label in CLASS_MAP:
    selected[label] = None

for country_dir in sorted(DATASET_ROOT.iterdir()):
    if not country_dir.is_dir():
        continue

    for xml_dir in country_dir.rglob("xmls"):
        image_dir = xml_dir.parent.parent / "images"

        for xml_file in sorted(xml_dir.glob("*.xml")):
            root = etree.parse(str(xml_file)).getroot()

            labels = [
                obj.findtext("name", default="").strip()
                for obj in root.findall("object")
            ]

            for label in CLASS_MAP:
                if selected[label] is not None:
                    continue

                if label not in labels:
                    continue

                image_path = None

                for extension in [".jpg", ".jpeg", ".png"]:
                    candidate = image_dir / (xml_file.stem + extension)
                    if candidate.exists():
                        image_path = candidate
                        break

                if image_path is not None:
                    selected[label] = (
                        country_dir.name,
                        xml_file,
                        image_path
                    )

    if all(selected[label] is not None for label in CLASS_MAP):
        break

if any(selected[label] is None for label in CLASS_MAP):
    raise RuntimeError("Could not find a sample for every target class.")

report_rows = []

for label, class_id in CLASS_MAP.items():
    country, xml_file, image_path = selected[label]

    root = etree.parse(str(xml_file)).getroot()

    width = int(root.findtext("size/width"))
    height = int(root.findtext("size/height"))

    converted = []
    invalid_boxes = 0

    for obj in root.findall("object"):
        name = obj.findtext("name", default="").strip()

        if name not in CLASS_MAP:
            continue

        box = obj.find("bndbox")

        xmin = float(box.findtext("xmin"))
        ymin = float(box.findtext("ymin"))
        xmax = float(box.findtext("xmax"))
        ymax = float(box.findtext("ymax"))

        if (
            width <= 0 or height <= 0
            or xmin < 0 or ymin < 0
            or xmax > width or ymax > height
            or xmax <= xmin or ymax <= ymin
        ):
            invalid_boxes += 1
            continue

        x_center = ((xmin + xmax) / 2) / width
        y_center = ((ymin + ymax) / 2) / height
        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height

        converted.append(
            f"{CLASS_MAP[name]} "
            f"{x_center:.6f} {y_center:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )

    output_name = f"{country}_{xml_file.stem}.txt"
    output_file = OUTPUT_DIR / output_name
    output_file.write_text(
        "\n".join(converted) + ("\n" if converted else ""),
        encoding="utf-8"
    )

    report_rows.append({
        "Country": country,
        "Image": image_path.name,
        "XML": xml_file.name,
        "Image Width": width,
        "Image Height": height,
        "Target Objects Converted": len(converted),
        "Invalid Boxes Skipped": invalid_boxes,
        "YOLO Label File": output_name
    })

report_path = OUTPUT_DIR / "prototype_conversion_report.csv"

with report_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=report_rows[0].keys())
    writer.writeheader()
    writer.writerows(report_rows)

print("\nYOLO CONVERSION PROTOTYPE")
for row in report_rows:
    print(row)

print("\nCLASS MAPPING")
for label, class_id in CLASS_MAP.items():
    print(class_id, "=", label)

print("\nOutput folder:", OUTPUT_DIR.resolve())
print("Report:", report_path.resolve())
