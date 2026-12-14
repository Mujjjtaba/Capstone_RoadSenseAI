"""
Inspect and verify per-split image counts, empty-label counts, and class distributions
for both prepared YOLO datasets (roadsense_yolo and roadsense_yolo_grouped).
Does not modify any dataset files.
"""
from collections import Counter
from pathlib import Path
import json


CLASS_NAMES = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}


def inspect_dataset(dataset_dir: Path) -> dict:
    summary = {"dataset": dataset_dir.name, "splits": {}, "total_images": 0, "total_objects": 0}
    for split in ["train", "val", "test"]:
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split

        images = list(img_dir.glob("*"))
        labels = list(lbl_dir.glob("*.txt"))
        img_stems = {p.stem for p in images}
        lbl_stems = {p.stem for p in labels}
        mismatch = len(img_stems ^ lbl_stems)

        class_counts = Counter()
        empty_files = 0
        invalid_lines = 0

        for lbl_path in labels:
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_files += 1
                continue
            for ln in lines:
                parts = ln.split()
                if len(parts) != 5:
                    invalid_lines += 1
                    continue
                cls_id = int(parts[0])
                if cls_id not in CLASS_NAMES:
                    invalid_lines += 1
                    continue
                class_counts[CLASS_NAMES[cls_id]] += 1

        split_objects = sum(class_counts.values())
        summary["splits"][split] = {
            "images": len(images),
            "labels": len(labels),
            "mismatch_count": mismatch,
            "empty_labels": empty_files,
            "objects": split_objects,
            "invalid_lines": invalid_lines,
            "classes": {name: class_counts[name] for name in CLASS_NAMES.values()},
        }
        summary["total_images"] += len(images)
        summary["total_objects"] += split_objects

    return summary


if __name__ == "__main__":
    results = {}
    for name in ["roadsense_yolo", "roadsense_yolo_grouped"]:
        ds_path = Path("dataset") / name
        results[name] = inspect_dataset(ds_path)

    out_path = Path("config") / "dataset_split_stats.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
