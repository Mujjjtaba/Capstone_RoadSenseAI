
from pathlib import Path
import pandas as pd

# Dataset location
DATASET_ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022\RDD2022"
)

# Project location
PROJECT_ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RoadSenseAI"
)

# Output directory
REPORT_DIR = PROJECT_ROOT / "dataset_audit" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}


def count_files(folder, extensions, recursive=False):

    if not folder.exists():
        return 0

    if recursive:
        files = folder.rglob("*")
    else:
        files = folder.iterdir()

    return sum(
        1
        for file in files
        if file.is_file() and file.suffix.lower() in extensions
    )


def audit_dataset_structure():

    results = []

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

            image_count = count_files(
                image_folder,
                IMAGE_EXTENSIONS
            )

            annotation_count = count_files(
                annotation_folder,
                {".xml"},
                recursive=True
            )

            results.append({
                "Country": country,
                "Split": split,
                "Images": image_count,
                "XML Annotations": annotation_count,
                "Image Folder Exists": image_folder.exists(),
                "Annotation Folder Exists": annotation_folder.exists()
            })

            print(f"\nCountry: {country}")
            print(f"Split: {split}")
            print(f"Images: {image_count}")
            print(f"XML Annotations: {annotation_count}")

    report = pd.DataFrame(results)

    output_file = REPORT_DIR / "dataset_structure_audit.csv"

    report.to_csv(output_file, index=False)

    print("\n====================================")
    print("DATASET STRUCTURE AUDIT COMPLETED")
    print("====================================")

    print(report.to_string(index=False))

    print("\nTotal images:", report["Images"].sum())
    print("Total XML annotations:", report["XML Annotations"].sum())

    print(f"\nReport saved at: {output_file}")


if __name__ == "__main__":
    audit_dataset_structure()
