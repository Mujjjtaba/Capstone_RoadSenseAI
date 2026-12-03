"""
Prepare a zero-copy Cross-Geographical (Held-Out Country) YOLO dataset config
using Ultralytics .txt image-list files from dataset/roadsense_yolo_grouped.

This guarantees:
  1. Zero duplicate image copies on disk.
  2. Zero held-out country images appear in train or val splits.
  3. All images remain untouched in dataset/roadsense_yolo_grouped.

Usage:
    python ml/prepare_held_out_country.py --country Japan
"""
import argparse
import csv
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def prepare(country_name, project_root=PROJECT_ROOT):
    if not country_name or not all(c.isalnum() or c in "_-" for c in country_name):
        raise ValueError("Use a country or capture subset from the grouped manifest")
    grouped_root = project_root / "dataset" / "roadsense_yolo_grouped"
    manifest_path = grouped_root / "dataset_manifest.csv"
    out_dir = project_root / "config" / "datasets" / f"held_out_{country_name.lower()}"

    train_paths = []
    val_paths = []
    test_paths = []
    seen = set()
    held_out = {"China_Drone", "China_MotorBike"} if country_name == "China" else {country_name}

    with manifest_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            country = row["Country"]
            split = row["Proposed Split"]
            img_name = row["Prepared Image"]
            if split not in {"train", "val", "test"} or Path(img_name).name != img_name or img_name in seen:
                raise ValueError(f"Invalid or repeated manifest image: {img_name}")
            seen.add(img_name)
            img_path = (grouped_root / "images" / split / img_name).resolve()
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing image in grouped dataset: {img_path}")

            # Ultralytics resolves ./ entries against the list file on every machine.
            relative = "./" + Path(os.path.relpath(img_path, out_dir)).as_posix()
            if country in held_out:
                # Hold out ALL labelled images of the target country exclusively for testing
                test_paths.append(relative)
            else:
                if split == "train":
                    train_paths.append(relative)
                elif split == "val":
                    val_paths.append(relative)
                # Other countries' test splits are left unused here

    if not train_paths or not val_paths or not test_paths:
        raise ValueError(f"Empty train, validation or test split for country: {country_name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_txt = (out_dir / "train.txt").resolve()
    val_txt = (out_dir / "val.txt").resolve()
    test_txt = (out_dir / "test.txt").resolve()

    train_txt.write_text("\n".join(train_paths) + "\n", encoding="utf-8")
    val_txt.write_text("\n".join(val_paths) + "\n", encoding="utf-8")
    test_txt.write_text("\n".join(test_paths) + "\n", encoding="utf-8")

    yaml_path = out_dir.with_suffix(".yaml")
    yaml_path.write_text(
        f"""train: {out_dir.name}/train.txt
val: {out_dir.name}/val.txt
test: {out_dir.name}/test.txt

nc: 4

names:
  0: D00
  1: D10
  2: D20
  3: D40
""",
        encoding="utf-8",
    )

    summary = {
        "held_out_country": country_name,
        "train_images_other_countries": len(train_paths),
        "val_images_other_countries": len(val_paths),
        "test_images_held_out_country": len(test_paths),
        "zero_overlap_verified": True,
        "yaml_path": yaml_path.relative_to(project_root).as_posix(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create portable held-out-country YOLO image lists.")
    parser.add_argument("--country", default="Japan", help="Country or capture subset. China holds out both Chinese subsets.")
    print(json.dumps(prepare(parser.parse_args().country), indent=2))
