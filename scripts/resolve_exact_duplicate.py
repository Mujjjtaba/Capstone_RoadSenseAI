from pathlib import Path
import pandas as pd
import shutil

root = Path("dataset/roadsense_yolo")

image_name = "United_States_United_States_003917.jpg"
label_name = "United_States_United_States_003917.txt"

image = root / "images/train" / image_name
label = root / "labels/train" / label_name

if not image.exists() or not label.exists():
    raise FileNotFoundError("Expected duplicate image or label not found.")

quarantine = root / "audit_quarantine"
quarantine.mkdir(exist_ok=True)

shutil.move(str(image), str(quarantine / image_name))
shutil.move(str(label), str(quarantine / label_name))

manifest_path = root / "dataset_manifest.csv"
manifest = pd.read_csv(manifest_path)

manifest = manifest[manifest["Prepared Image"] != image_name]
manifest.to_csv(manifest_path, index=False)

excluded_path = root / "excluded_images.csv"
excluded = pd.read_csv(excluded_path)

new_row = pd.DataFrame([{
    "Country": "United_States",
    "Image": "United_States_003917.jpg",
    "Reason": "Exact duplicate image; conflicting annotations; retained 001623"
}])

excluded = pd.concat([excluded, new_row], ignore_index=True)
excluded.to_csv(excluded_path, index=False)

print("DUPLICATE EXCLUDED SUCCESSFULLY")
print("Remaining manifest images:", len(manifest))
print("Remaining target objects:", manifest["Target Objects"].sum())
print("Quarantined files:", quarantine.resolve())
