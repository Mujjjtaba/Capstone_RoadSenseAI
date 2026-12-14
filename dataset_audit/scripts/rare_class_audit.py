
from pathlib import Path
from lxml import etree
import pandas as pd

DATASET_ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022\RDD2022"
)

PROJECT_ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RoadSenseAI"
)

REPORT_DIR = PROJECT_ROOT / "dataset_audit" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RARE_CLASSES = {
    "D0w0",
    "Block crack",
    "D11",
    "D01",
    "D43"
}

records = []

for country_folder in sorted(DATASET_ROOT.iterdir()):

    if not country_folder.is_dir():
        continue

    country = country_folder.name

    annotation_folder = (
        country_folder
        / country
        / "train"
        / "annotations"
        / "xmls"
    )

    if not annotation_folder.exists():
        continue

    print(f"\nProcessing: {country}")

    for xml_file in annotation_folder.glob("*.xml"):

        try:
            tree = etree.parse(str(xml_file))
            root = tree.getroot()

            filename_element = root.find("filename")

            image_name = (
                filename_element.text
                if filename_element is not None
                else xml_file.stem + ".jpg"
            )

            for obj in root.findall("object"):

                name_element = obj.find("name")

                if name_element is None or not name_element.text:
                    continue

                class_name = name_element.text.strip()

                if class_name not in RARE_CLASSES:
                    continue

                box = obj.find("bndbox")

                if box is None:
                    xmin = ymin = xmax = ymax = None
                else:
                    def get_value(tag):
                        element = box.find(tag)
                        return element.text if element is not None else None

                    xmin = get_value("xmin")
                    ymin = get_value("ymin")
                    xmax = get_value("xmax")
                    ymax = get_value("ymax")

                records.append({
                    "Country": country,
                    "Image": image_name,
                    "XML File": xml_file.name,
                    "Class": class_name,
                    "xmin": xmin,
                    "ymin": ymin,
                    "xmax": xmax,
                    "ymax": ymax
                })

        except Exception as error:
            print(f"Error in {xml_file.name}: {error}")

df = pd.DataFrame(records)

report_path = REPORT_DIR / "rare_class_annotations.csv"
df.to_csv(report_path, index=False)

print("\n========== RARE CLASS AUDIT ==========")

if not df.empty:
    print(
        df.groupby(["Country", "Class"])
        .size()
        .rename("Object Count")
        .to_string()
    )

    print("\nTotal rare-class objects:", len(df))
    print("\nAll rare-class annotations:")
    print(df.to_string(index=False))
else:
    print("No rare-class annotations found.")

print("\nReport saved at:")
print(report_path)
