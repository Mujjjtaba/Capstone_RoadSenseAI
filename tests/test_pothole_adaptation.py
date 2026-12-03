"""Regression tests for preservation, class remapping, and manifest weighting."""
import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from scripts import prepare_pothole_adaptation as preparation


def snapshot(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob("*") if p.is_file()}


class TestPotholePreparation(unittest.TestCase):
    def test_remap_weighting_dedup_and_preservation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            grouped = root / "dataset/roadsense_yolo_grouped"
            for i, split in enumerate(("train", "val", "test")):
                (grouped / "images" / split).mkdir(parents=True)
                (grouped / "labels" / split).mkdir(parents=True)
                Image.new("RGB", (24, 24), (i, 10, 20)).save(grouped / "images" / split / "rdd.jpg")
                (grouped / "labels" / split / "rdd.txt").write_text("3 0.5 0.5 0.2 0.2\n")
            before = snapshot(grouped)
            raw = root / "raw"
            raw.mkdir()
            for i in range(12):
                Image.new("RGB", (24, 24), (50 + i * 10, 100, 50)).save(raw / f"{i}.png")
                (raw / f"{i}.txt").write_text("0 0.5 0.5 0.4 0.4\n")
            (raw / "duplicate.jpg").write_bytes((grouped / "images/test/rdd.jpg").read_bytes())
            (raw / "duplicate.txt").write_text("0 0.5 0.5 0.4 0.4\n")
            wet_images, wet_labels = root / "wet/IMG", root / "wet/TXT"
            wet_images.mkdir(parents=True)
            wet_labels.mkdir(parents=True)
            for i in range(2):
                Image.new("RGB", (24, 24), (10, 20 + i * 10, 200)).save(wet_images / f"wet{i}.png")
                (wet_labels / f"wet{i}.txt").write_text("0 0.5 0.5 0.4 0.4\n")
            wet_before = snapshot(root / "wet")
            output = root / "config/datasets/pothole_adapted"
            with patch.multiple(preparation, ROOT=root, SUPPLEMENTAL=root / "dataset/pothole_supplemental", OUTPUT=output):
                args = argparse.Namespace(archive=None, raw=str(raw), source_class=0,
                                          seed=42, supp_repeat=2, rdd_d40_repeat=2,
                                          wet_images=wet_images, wet_labels=wet_labels)
                preparation.prepare(args)
                with self.assertRaises(FileExistsError):
                    preparation.prepare(args)
            self.assertEqual(before, snapshot(grouped))
            self.assertEqual(wet_before, snapshot(root / "wet"))
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(len(summary["rejected"]), 1)
            self.assertEqual(summary["supplemental_counts"], {"val": 1, "test": 1, "train": 12})
            self.assertEqual(summary["train_entries"], 26)
            train = (output / "train.txt").read_text().splitlines()
            for split in ("val", "test"):
                self.assertTrue(set(train).isdisjoint((output / f"supplemental_{split}.txt").read_text().splitlines()))
            for label in (root / "dataset/pothole_supplemental/prepared/labels").rglob("*.txt"):
                self.assertTrue(label.read_text().startswith("3 "))

    def test_invalid_labels_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            label = Path(temporary) / "label.txt"
            for row in ("1 0.5 0.5 0.1 0.1", "0 nan 0.5 0.1 0.1", "0 0.5 0.5 0 0.1", "0 0.5 0.5"):
                label.write_text(row)
                with self.subTest(row=row), self.assertRaises(ValueError):
                    preparation.read_boxes(label, {0})


class TestIsolatedDatasetIO(unittest.TestCase):
    def test_actual_ultralytics_scan_writes_cache_outside_dataset(self):
        from ml.train_adapted import isolated_dataset_io
        from ultralytics.data.dataset import YOLODataset
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images, labels = root / "preserved/images/train", root / "preserved/labels/train"
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            Image.new("RGB", (32, 32), "gray").save(images / "sample.jpg")
            (labels / "sample.txt").write_text("3 0.5 0.5 0.2 0.2\n")
            before = snapshot(root / "preserved")
            cache = root / "isolated_cache"
            manifest = root / "oversampled.txt"
            manifest.write_text((str(images / "sample.jpg") + "\n") * 2)
            with isolated_dataset_io(cache):
                dataset = YOLODataset(img_path=str(manifest), imgsz=64, batch_size=1,
                                      augment=False, cache=False, data={"names": preparation.NAMES, "nc": 4})
            self.assertEqual(len(dataset), 2)
            self.assertEqual(before, snapshot(root / "preserved"))
            self.assertEqual(len(list(cache.glob("*.cache"))), 1)

    def test_corrupt_jpeg_is_rejected_without_repair(self):
        from ml.train_adapted import isolated_dataset_io
        from ultralytics.data import utils
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "bad.jpg"
            Image.new("RGB", (32, 32), "gray").save(image)
            image.write_bytes(image.read_bytes()[:-2])
            before = image.read_bytes()
            with isolated_dataset_io(root / "cache"), self.assertRaises(ValueError):
                utils.check_image(str(image))
            self.assertEqual(image.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
