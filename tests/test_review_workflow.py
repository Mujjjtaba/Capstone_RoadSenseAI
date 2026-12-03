"""Isolated workflow tests: no production database, images or model required."""
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.database import Base, get_db
from backend.models import DetectionResult, Inspection
from backend.workflow import router
from ml.association import associate_frames
from ml.evaluate_local import load_reviewed_dataset, match_counts
from ml.train_reviewed import build_training_lists


class ReviewWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.engine = create_engine(f"sqlite:///{self.root / 'test.db'}", connect_args={"check_same_thread": False})
        Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine)
        app = FastAPI()
        app.include_router(router)
        def db():
            with self.sessions() as session:
                yield session
        app.dependency_overrides[get_db] = db
        self.client = TestClient(app)
        self.storage = patch("backend.workflow.ORIGINALS", self.root)
        self.storage.start()
        for n in (1, 2, 3):
            cv2.imwrite(str(self.root / f"{n}.png"), np.full((100, 200, 3), n * 40, dtype=np.uint8))
            with self.sessions() as session:
                item = Inspection(id=n, original_filename=f"{n}.png", annotated_filename=f"ann{n}.jpg",
                                  model_version="fixture", image_width=200, image_height=100,
                                  total_detections=1, latitude=12.0, longitude=77.0)
                session.add(item)
                session.flush()
                session.add(DetectionResult(inspection_id=n, class_id=3, class_name="D40", description="Pothole",
                                            confidence=0.7, x1=10, y1=10, x2=50, y2=50, area_ratio=0.08))
                session.commit()

    def tearDown(self):
        self.client.close()
        self.storage.stop()
        self.engine.dispose()
        self.tmp.cleanup()

    def payload(self, n=1):
        r = self.client.get(f"/api/inspections/{n}/review")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        for key in ("prioritisation", "updated_at", "after_image_url"):
            data.pop(key)
        return data

    def save(self, data, n=1):
        return self.client.put(f"/api/inspections/{n}/review", json=data)

    def test_review_preserves_model_predictions_and_has_revision_history(self):
        data = self.payload()
        data.update(reviewer="Inspector", reviewed=True, annotations=[])
        response = self.save(data)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["revision"], 1)
        self.assertEqual(response.json()["prioritisation"]["priority_label"], "None Detected")
        with self.sessions() as session:
            self.assertEqual(session.query(DetectionResult).count(), 3)
            self.assertEqual(session.get(Inspection, 1).total_detections, 1)
        self.assertEqual(self.save(data).status_code, 409)
        second = self.payload()
        second.update(repair_notes="Verified negative scene")
        self.assertEqual(self.save(second).status_code, 200)
        history = self.client.get("/api/inspections/1/review/events").json()
        self.assertEqual([h["revision"] for h in history], [2, 1])
        self.assertEqual(history[-1]["review"]["annotations"], [])

    def test_box_and_workflow_validation(self):
        for box in ([20, 20, 10, 50], [-1, 0, 10, 10], [0, 0, 201, 90]):
            data = self.payload()
            data["annotations"] = [{"class_id": 3, "bbox_xyxy": box}]
            self.assertEqual(self.save(data).status_code, 422)
        data = self.payload()
        data.update(reviewed=True, reviewer="")
        self.assertEqual(self.save(data).status_code, 422)
        data.update(reviewer="Inspector", repair_status="repaired", assignment="Team A")
        self.assertEqual(self.save(data).status_code, 422)
        data.update(repair_status="unassigned", verified_priority="High")
        self.assertEqual(self.save(data).status_code, 422)
        data.update(priority_reason="Verified exposed edge next to cycle lane")
        self.assertEqual(self.save(data).json()["prioritisation"]["priority_label"], "High")

    def test_evidence_and_verified_repair(self):
        bad = self.client.post("/api/repair-evidence", files={"file": ("bad.jpg", b"bad", "image/jpeg")})
        self.assertEqual(bad.status_code, 422)
        raw = (self.root / "2.png").read_bytes()
        upload = self.client.post("/api/repair-evidence", files={"file": ("after.png", raw, "image/png")})
        self.assertEqual(upload.status_code, 200)
        data = self.payload()
        data.update(reviewer="Inspector", reviewed=True, assignment="Team A", repair_status="verified",
                    after_filename=upload.json()["filename"])
        self.assertEqual(self.save(data).status_code, 200)
        rows = self.client.get("/api/maintenance").json()["items"]
        self.assertEqual(next(r for r in rows if r["inspection_id"] == 1)["review"]["repair_status"], "verified")

    def test_export_negative_labels_and_scene_split_protection(self):
        data = self.payload()
        data.update(reviewer="Inspector", reviewed=True, group_id="road-a", dataset_split="train", annotations=[])
        self.assertEqual(self.save(data).status_code, 200)
        second = self.payload(2)
        second.update(reviewer="Inspector", reviewed=True, group_id="road-a", dataset_split="test")
        self.assertEqual(self.save(second, 2).status_code, 409)
        second.update(group_id="road-b", dataset_split="val")
        self.assertEqual(self.save(second, 2).status_code, 200)
        export = self.client.get("/api/datasets/reviewed/export")
        self.assertEqual(export.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(export.content)) as archive:
            self.assertEqual(archive.read("labels/train/inspection_1.txt"), b"")
            self.assertTrue(archive.read("labels/val/inspection_2.txt").startswith(b"3 "))
            target = self.root / "export"
            archive.extractall(target)
        rows = load_reviewed_dataset(target)
        self.assertEqual(len(rows), 2)
        (target / "labels/val/inspection_2.txt").write_text("")
        with self.assertRaisesRegex(ValueError, "Labels differ"):
            load_reviewed_dataset(target)

    def test_identical_images_cannot_cross_splits_or_conflict(self):
        (self.root / "2.png").write_bytes((self.root / "1.png").read_bytes())
        data = self.payload()
        data.update(reviewer="Inspector", reviewed=True, group_id="a", dataset_split="train")
        self.assertEqual(self.save(data).status_code, 200)
        second = self.payload(2)
        second.update(reviewer="Inspector", reviewed=True, group_id="b", dataset_split="test")
        self.assertEqual(self.save(second, 2).status_code, 409)
        second.update(dataset_split="train", annotations=[])
        self.assertEqual(self.save(second, 2).status_code, 200)
        self.assertEqual(self.client.get("/api/datasets/reviewed/export").status_code, 409)

    def test_nearby_is_suggestion_and_grouping_is_explicit(self):
        self.assertEqual(len(self.client.get("/api/inspections/1/nearby").json()), 2)
        self.assertEqual(self.client.get("/api/maintenance").json()["unique_scene_count"], 3)


class EvaluationAndAssociationTests(unittest.TestCase):
    def test_fine_tuning_excludes_local_validation_and_test(self):
        import hashlib
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for split in ("train", "val", "test"):
                folder = root / "images" / split
                folder.mkdir(parents=True)
                (folder / "rdd.jpg").write_bytes(split.encode())
            rows = [{"absolute_image": str(root / f"local_{s}.jpg"),
                     "sha256": hashlib.sha256(f"local_{s}".encode()).hexdigest(),
                     "review": {"dataset_split": s}} for s in ("train", "val", "test")]
            lists = build_training_lists(rows, root)
            self.assertEqual(lists["train"], [root / "images/train/rdd.jpg", root / "local_train.jpg"])
            self.assertEqual(lists["val"], [root / "images/val/rdd.jpg"])
            rows[0]["sha256"] = hashlib.sha256(b"test").hexdigest()
            with self.assertRaisesRegex(ValueError, "exact RDD copy"):
                build_training_lists(rows, root)

    def test_matching_does_not_count_two_predictions_as_two_true_positives(self):
        truth = [{"class_id": 3, "bbox_xyxy": [0, 0, 10, 10]}]
        predictions = [{**truth[0], "confidence": 0.9}, {**truth[0], "confidence": 0.8}]
        self.assertEqual(match_counts(predictions, truth, 0.25)[3], {"tp": 1, "fp": 1, "fn": 0})
        self.assertEqual(match_counts(predictions, [], 0.25)[3]["fp"], 2)
        self.assertEqual(match_counts([], truth, 0.25)[3]["fn"], 1)

    def test_adjacent_associations_are_one_to_one_and_class_specific(self):
        def det(c=3):
            return {"class_id": c, "class_name": "D40" if c == 3 else "D00", "bbox_xyxy": [0, 0, 10, 10]}
        frames = [{"timestamp_sec": 0, "detections": [det()]},
                  {"timestamp_sec": 1, "detections": [det(), det(), det(0)]},
                  {"timestamp_sec": 2, "detections": []},
                  {"timestamp_sec": 3, "detections": [det()]}]
        tracks = associate_frames(frames)
        self.assertEqual(len(tracks), 4)
        self.assertEqual(sorted(t["observations"] for t in tracks), [1, 1, 1, 2])


if __name__ == "__main__":
    unittest.main()
