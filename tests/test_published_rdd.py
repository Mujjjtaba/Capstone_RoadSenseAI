"""Check the published partition and label records without downloading road images."""
import csv
import gzip
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/rdd2022"


class TestPublishedRDD(unittest.TestCase):
    def test_records_match_both_experiments(self):
        stats = json.loads((ROOT / "config/dataset_split_stats.json").read_text())
        names = {}
        counts = defaultdict(Counter)
        with (DATA / "splits.csv").open(newline="") as splits, gzip.open(
            DATA / "annotations.csv.gz", "rt", newline=""
        ) as boxes:
            for row, annotation in zip(csv.DictReader(splits), csv.DictReader(boxes), strict=True):
                name = row["Prepared Image"]
                self.assertEqual(annotation["Prepared Image"], name)
                self.assertNotIn(name, names)
                names[name] = row["Proposed Split"]
                lines = annotation["YOLO labels"].splitlines()
                self.assertEqual(len(lines), int(row["Target Objects"]))
                for line in lines:
                    cls, *coords = line.split()
                    self.assertIn(cls, ("0", "1", "2", "3"))
                    self.assertEqual(len(coords), 4)
                    self.assertTrue(all(0 <= float(v) <= 1 for v in coords))
                for dataset, key in (("roadsense_yolo", "Split"), ("roadsense_yolo_grouped", "Proposed Split")):
                    counts[dataset, row[key]].update(images=1, objects=len(lines), empty_labels=int(not lines))
        for dataset in ("roadsense_yolo", "roadsense_yolo_grouped"):
            for split, expected in stats[dataset]["splits"].items():
                for measure in ("images", "objects", "empty_labels"):
                    self.assertEqual(counts[dataset, split][measure], expected[measure])
        groups = defaultdict(set)
        with (DATA / "similarity_groups.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                groups[row["Group ID"]].add(names[row["Image"]])
        self.assertEqual(len(groups), 129)
        self.assertTrue(all(len(splits) == 1 for splits in groups.values()))
