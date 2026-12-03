import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scripts.prepare_grouped_pilot import prepare
from scripts.review_mixed_potholes import build


class TestGroupedTraining(unittest.TestCase):
    def test_resume_restores_original_settings_and_refuses_active_or_finished_runs(self):
        from ml import train
        from filelock import FileLock, Timeout
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "runs/experiment"
            (run / "weights").mkdir(parents=True)
            (root / "config").mkdir()
            cfg = {"data": "data.yaml", "model": "base.pt", "description": "test", "epochs": 3,
                   "imgsz": 640, "batch": 8, "workers": 0}
            (root / "config/experiments.json").write_text(json.dumps({"common": cfg, "experiments": {"experiment": {}}}))
            (root / "data.yaml").touch()
            (run / "training_config.json").write_text(json.dumps(cfg))
            (run / "weights/last.pt").touch()
            (run / "results.csv").write_text("epoch,time\n1,15\n2,30\n")
            with patch.object(train, "PROJECT_ROOT", root), patch.object(train, "YOLO") as model, \
                 patch.object(train, "collect_environment_info", return_value={"gpu_name": None, "gpu_vram_gb": None}), \
                 patch.object(train.torch.cuda, "is_available", return_value=False), \
                 patch.object(sys, "argv", ["train", "--experiment", "experiment", "--resume"]):
                model.return_value.ckpt = {"epoch": 1, "optimizer": {"state": {}}}
                with FileLock(run / ".trainer.lock"), self.assertRaises(Timeout):
                    train.main()
                model.assert_not_called()
                train.main()
                options = model.return_value.train.call_args.kwargs
                self.assertEqual(Path(options["resume"]), run / "weights/last.pt")
                self.assertEqual(options["batch"], 8)
                metadata = json.loads((run / "experiment_metadata.json").read_text())
                self.assertEqual(metadata["resumed_from_epoch"], 2)
                self.assertGreaterEqual(metadata["training_seconds"], 30)
                with self.assertRaises(SystemExit):
                    train.main()

    def test_raw_converter_keeps_valid_negatives_and_audits_rejections(self):
        script = Path(__file__).resolve().parents[1] / "scripts/build_yolo_dataset.py"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "raw/Japan/train"
            images, annotations = folder / "images", folder / "annotations/xmls"
            images.mkdir(parents=True)
            annotations.mkdir(parents=True)
            valid_box = "<bndbox><xmin>1</xmin><ymin>1</ymin><xmax>20</xmax><ymax>20</ymax></bndbox>"
            pothole = f"<object><name>D40</name>{valid_box}</object>"
            repair = f"<object><name>Repair</name>{valid_box}</object>"
            for name, objects in {"negative": "", "good": pothole, "mixed": pothole + repair,
                                  "repair": repair, "nan": pothole.replace("<xmin>1", "<xmin>NaN"),
                                  "missing_box": "<object><name>D40</name></object>"}.items():
                Image.new("RGB", (32, 32)).save(images / f"{name}.jpg")
                (annotations / f"{name}.xml").write_text(
                    f"<annotation><size><width>32</width><height>32</height></size>{objects}</annotation>")
            (annotations / "invalid.xml").write_text("<annotation>")
            output = root / "converted"
            subprocess.run([sys.executable, str(script), "--source", str(root / "raw"), "--output", str(output)],
                           check=True, capture_output=True)
            with (output / "dataset_manifest.csv").open(newline="") as stream:
                prepared = {row["Original Image"]: row["Target Objects"] for row in csv.DictReader(stream)}
            self.assertEqual(prepared, {"negative.jpg": "0", "good.jpg": "1"})
            with (output / "excluded_images.csv").open(newline="") as stream:
                excluded = {Path(row["Image"]).stem: row["Reason"] for row in csv.DictReader(stream)}
            self.assertEqual(excluded, {"mixed": "Mixed target and non-target labels", "repair": "Non-target labels only",
                                       "nan": "Invalid target bounding box", "missing_box": "Invalid target bounding box",
                                       "invalid": "Malformed XML"})
            audit = root / "audit"
            subprocess.run([sys.executable, str(script), "--source", str(root / "raw"), "--output", str(audit),
                            "--audit-only"], check=True, capture_output=True)
            self.assertEqual((audit / "eligible_images.csv").read_bytes(), (output / "dataset_manifest.csv").read_bytes())
            self.assertEqual({p.name for p in audit.iterdir()}, {"eligible_images.csv", "excluded_images.csv"})

    def test_portable_country_holdout_uses_both_chinese_capture_subsets(self):
        from ml.prepare_held_out_country import prepare as prepare_holdout
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "original"
            dataset = root / "dataset/roadsense_yolo_grouped"
            entries = [("China_Drone", "a.jpg", "val"), ("China_MotorBike", "b.jpg", "train"),
                       ("Japan", "c.jpg", "train"), ("Japan", "d.jpg", "val")]
            for _, name, split in entries:
                path = dataset / "images" / split / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            with (dataset / "dataset_manifest.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("Country", "Prepared Image", "Proposed Split"))
                writer.writerows(entries)
            summary = prepare_holdout("China", root)
            self.assertEqual(summary["test_images_held_out_country"], 2)
            moved = root.rename(Path(temp) / "relocated checkout")
            cfg = moved / "config/datasets/held_out_china"
            for split, names in (("train", ["c.jpg"]), ("val", ["d.jpg"]), ("test", ["a.jpg", "b.jpg"])):
                paths = (cfg / f"{split}.txt").read_text().splitlines()
                self.assertTrue(all(p.startswith("./") and (cfg / p).is_file() for p in paths))
                self.assertEqual([Path(p).name for p in paths], names)
            with self.assertRaises(ValueError):
                prepare_holdout("missing", moved)
            self.assertFalse((moved / "config/datasets/held_out_missing").exists())

    def test_sampling_uses_only_final_train_and_keeps_all_validation_images(self):
        fields = ("Country", "Prepared Image", "Split", "Proposed Split", "Target Objects")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            entries = []
            for index, (split, label) in enumerate([("train", "3"), ("train", "0"), ("train", ""),
                                                     ("train", "3"), ("val", ""), ("test", "")]):
                name = f"{index}.jpg"
                # Deliberately disagree with the pre-grouping split.
                entries.append(("A", name, "test" if split == "train" else "train", split, int(bool(label))))
                if split != "test":
                    image = root / "images" / split / name
                    image.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (16, 16)).save(image)
                if split == "train":
                    dest = root / "labels" / split / f"{index}.txt"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(f"{label} 0.5 0.5 0.2 0.2\n" if label else "")
            with (root / "dataset_manifest.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                writer.writerows(entries)
            with patch("scripts.prepare_grouped_pilot.LIMITS", {"pothole": 1, "other_damage": 1, "negative": 1}):
                summary = prepare(root, root / "one")
                prepare(root, root / "two")
            self.assertEqual(summary["train_images"], 3)
            train = (root / "one/train.txt").read_text()
            self.assertEqual(train, (root / "two/train.txt").read_text())
            self.assertTrue(all(Path(p).parent.name == "train" for p in train.splitlines()))
            self.assertEqual((root / "one/val.txt").read_text().splitlines(), [(root / "images/val/4.jpg").as_posix()])
            with self.assertRaises(FileExistsError):
                prepare(root, root / "one")

    def test_review_exports_mixed_only_and_leaves_decisions_blank(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            buf = io.BytesIO()
            Image.new("RGB", (32, 24)).save(buf, format="JPEG")
            box = "<bndbox><xmin>2</xmin><ymin>3</ymin><xmax>12</xmax><ymax>15</ymax></bndbox>"
            with zipfile.ZipFile(root / "Japan.zip", "w") as z:
                for i, labels in enumerate([["D40", "Repair"], ["D40"], ["Repair"]]):
                    objects = "".join(f"<object><name>{label}</name>{box}</object>" for label in labels)
                    xml = f"<annotation><size><width>32</width><height>24</height></size>{objects}</annotation>"
                    z.writestr(f"Japan/train/annotations/xmls/{i}.xml", xml)
                    z.writestr(f"Japan/train/images/{i}.jpg", buf.getvalue())
            output = root / "review"
            self.assertEqual(build(root, output)["potholes_by_country"], {"Japan": 1})
            with (output / "review.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["decision"], "")
            self.assertTrue((output / rows[0]["preview"]).is_file())

    def test_fixed_threshold_and_average_precision_with_duplicate_prediction(self):
        from ml.evaluate_grouped import at_false_alarm_budget, report_class
        from ml.evaluate_local import match_detections
        annotation = {"class_id": 3, "bbox_xyxy": [0, 0, 20, 20]}
        predictions = [{**annotation, "confidence": c} for c in (0.2, 0.9)]
        matches = list(match_detections(predictions, [annotation], 0.001))
        scores = [(p["confidence"], idx is not None) for p, idx in matches]
        report = report_class(scores, 2, 0.25)
        self.assertEqual((report["tp"], report["fp"], report["fn"]), (1, 0, 1))
        self.assertTrue(0 < report["ap50"] < 1)
        self.assertEqual(report_class(scores, 2, 0.1)["fp"], 1)
        self.assertIsNone(report_class([], 0, 0.25)["ap50"])
        tied = [(0.9, True), (0.6, False), (0.6, True)]
        self.assertEqual(at_false_alarm_budget(tied, 0)["tp"], 1)
        self.assertEqual(at_false_alarm_budget(tied, 1)["tp"], 2)

    def test_error_neighbors_keep_wrong_class_or_low_confidence_evidence(self):
        from ml.evaluate_grouped import error_record
        box = {"class_id": 3, "bbox_xyxy": [0, 0, 20, 20]}
        crack = {**box, "class_id": 0, "confidence": 0.12}
        record = error_record("miss", "frame.jpg", "Japan", box, [crack])
        self.assertEqual((record["neighbor_class"], record["neighbor_score"], record["neighbor_iou"]),
                         ("D00", 0.12, 1))
        empty = error_record("false_detection", "frame.jpg", "Japan", crack, [])
        self.assertEqual(empty["neighbor_class"], "")
        self.assertIsNone(empty["neighbor_score"])
