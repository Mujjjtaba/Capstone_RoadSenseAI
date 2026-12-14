
from pathlib import Path
from collections import Counter, defaultdict
import pandas as pd
from lxml import etree

DATASET_ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022\RDD2022"
)

PROJECT_ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RoadSenseAI"
)

REPORT_DIR = PROJECT_ROOT / "dataset_audit" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

class_counts = defaultdict(Counter)
class_image_counts = defaultdict(Counter)
image_counts = Counter()
empty_counts = Counter()
total_objects = Counter()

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
        print(f"Annotations not found: {country}")
        continue

    print(f"\nProcessing: {country}")

    xml_files = list(annotation_folder.glob("*.xml"))

    for xml_file in xml_files:

        try:
            tree = etree.parse(str(xml_file))
            objects = tree.findall(".//object")

            image_counts[country] += 1

            if not objects:
                empty_counts[country] += 1

            classes_in_image = set()

            for obj in objects:

                name_element = obj.find("name")

                if name_element is None or not name_element.text:
                    continue

                class_name = name_element.text.strip()

                class_counts[country][class_name] += 1
                classes_in_image.add(class_name)
                total_objects[country] += 1

            for class_name in classes_in_image:
                class_image_counts[country][class_name] += 1

        except Exception as error:
            print(f"Error in {xml_file.name}: {error}")

# Create object-count report
all_classes = sorted({
    class_name
    for country in class_counts
    for class_name in class_counts[country]
})

rows = []

for country in sorted(image_counts):

    for class_name in all_classes:

        count = class_counts[country][class_name]

        percentage = (
            count / total_objects[country] * 100
            if total_objects[country] else 0
        )

        rows.append({
            "Country": country,
            "Class": class_name,
            "Object Count": count,
            "Percentage of Country Objects": round(percentage, 3),
            "Images Containing Class": class_image_counts[country][class_name]
        })

distribution_df = pd.DataFrame(rows)

distribution_path = REPORT_DIR / "country_class_distribution.csv"
distribution_df.to_csv(distribution_path, index=False)

# Create country summary
summary_rows = []

for country in sorted(image_counts):

    summary_rows.append({
        "Country": country,
        "Annotated Images": image_counts[country],
        "Empty Annotations": empty_counts[country],
        "Positive Images": image_counts[country] - empty_counts[country],
        "Total Objects": total_objects[country],
        "Unique Classes": len(class_counts[country])
    })

summary_df = pd.DataFrame(summary_rows)

summary_path = REPORT_DIR / "country_class_summary.csv"
summary_df.to_csv(summary_path, index=False)

print("\n========== COUNTRY CLASS DISTRIBUTION ==========")
print(distribution_df.to_string(index=False))

print("\n========== COUNTRY SUMMARY ==========")
print(summary_df.to_string(index=False))

print("\nReports saved successfully:")
print(distribution_path)
print(summary_path)
