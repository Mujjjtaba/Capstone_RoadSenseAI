"""Restore a recorded RDD partition from the publisher's country ZIPs and project labels."""
import argparse
import csv
import gzip
import shutil
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "data/rdd2022"


def restore(archives, partition, output):
    with (RECORDS / "splits.csv").open(newline="", encoding="utf-8") as stream:
        entries = list(csv.DictReader(stream))
    split_key = "Proposed Split" if partition == "grouped" else "Split"
    fields = list(entries[0]) if partition == "grouped" else list(entries[0])[:6]
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp, ExitStack() as stack:
        stage = Path(tmp) / "prepared"
        for split in ("train", "val", "test"):
            for kind in ("images", "labels"):
                (stage / kind / split).mkdir(parents=True)
        sources = {
            country: stack.enter_context(ZipFile(archives / (country + ".zip")))
            for country in sorted({row["Country"] for row in entries})
        }
        counts = Counter()
        with gzip.open(RECORDS / "annotations.csv.gz", "rt", newline="", encoding="utf-8") as stream:
            for row, record in zip(entries, csv.DictReader(stream), strict=True):
                name = row["Prepared Image"]
                split = row[split_key]
                if name != record["Prepared Image"] or Path(name).name != name or split not in ("train", "val", "test"):
                    raise ValueError(f"Invalid partition entry for {name}")
                archive = sources[row["Country"]]
                member = archive.getinfo(record["Source member"])
                if f"{member.CRC:08x}" != record["CRC32"]:
                    raise ValueError(f"Image differs from published version: {name}")
                lines = record["YOLO labels"].splitlines()
                if len(lines) != int(row["Target Objects"]):
                    raise ValueError(f"Label count differs for {name}")
                with archive.open(member) as src, (stage / "images" / split / name).open("xb") as dest:
                    shutil.copyfileobj(src, dest)
                label = stage / "labels" / split / Path(name).with_suffix(".txt")
                label.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
                counts[split] += 1
        with (stage / "dataset_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(entries)
        (stage / "data.yaml").write_text(
            "train: images/train\nval: images/val\ntest: images/test\nnc: 4\nnames: [D00, D10, D20, D40]\n",
            encoding="utf-8",
        )
        stage.rename(output)
    print(f"Restored {sum(counts.values())} images to {output}: {dict(counts)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True, help="Directory containing the seven country ZIPs")
    parser.add_argument("--partition", choices=["random", "grouped"], required=True)
    parser.add_argument("--output", type=Path, help="New output directory")
    args = parser.parse_args()
    folder = "roadsense_yolo_grouped" if args.partition == "grouped" else "roadsense_yolo"
    restore(args.archives, args.partition, args.output or ROOT / "dataset" / folder)
