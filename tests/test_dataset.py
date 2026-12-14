"""Dataset integrity unit tests for RoadSense AI."""
import csv
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestPreparedDatasets(unittest.TestCase):
    DATASETS = ["roadsense_yolo", "roadsense_yolo_grouped"]

    @classmethod
    def setUpClass(cls):
        if all(not (PROJECT_ROOT / "dataset" / name).exists() for name in cls.DATASETS):
            raise unittest.SkipTest("Restore both optional RDD partitions to run filesystem integrity checks.")

    def test_datasets_and_splits_exist(self):
        for ds in self.DATASETS:
            ds_root = PROJECT_ROOT / "dataset" / ds
            self.assertTrue(ds_root.is_dir(), f"Missing dataset: {ds_root}")
            self.assertTrue((ds_root / "data.yaml").is_file())
            self.assertTrue((ds_root / "dataset_manifest.csv").is_file())
            for split in ["train", "val", "test"]:
                self.assertTrue((ds_root / "images" / split).is_dir())
                self.assertTrue((ds_root / "labels" / split).is_dir())

    def test_sample_labels_valid_and_manifest_readable(self):
        for ds in self.DATASETS:
            ds_root = PROJECT_ROOT / "dataset" / ds
            with (ds_root / "dataset_manifest.csv").open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                first_row = next(reader)
                self.assertIn("Prepared Image", first_row)

            # Spot-check 20 test labels
            sample_labels = sorted((ds_root / "labels" / "test").glob("*.txt"))[:20]
            self.assertGreater(len(sample_labels), 0)
            for lbl_path in sample_labels:
                img_candidates = list((ds_root / "images" / "test").glob(lbl_path.stem + ".*"))
                self.assertEqual(len(img_candidates), 1, f"Missing image for {lbl_path.name}")
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    parts = line.split()
                    self.assertEqual(len(parts), 5)
                    cls_id = int(parts[0])
                    self.assertIn(cls_id, {0, 1, 2, 3})
                    coords = [float(x) for x in parts[1:]]
                    for c in coords:
                        self.assertGreaterEqual(c, 0.0)
                        self.assertLessEqual(c, 1.0)
                    self.assertGreater(coords[2], 0.0)
                    self.assertGreater(coords[3], 0.0)


if __name__ == "__main__":
    unittest.main()
