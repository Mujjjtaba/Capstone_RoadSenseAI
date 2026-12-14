"""End-to-end backend API & database integration tests for RoadSense AI."""
import os
import unittest
import tempfile
from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Force CPU during automated tests so we never contend with background GPU training
os.environ.setdefault("ROADSENSE_DEVICE", "cpu")

from backend.app import app
from backend.database import Base, get_db
import backend.app as backend_module
import backend.workflow as workflow_module

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestBackendIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = ExitStack()
        temporary = Path(cls.resources.enter_context(tempfile.TemporaryDirectory()))
        cls.test_engine = create_engine(f"sqlite:///{temporary / 'test.db'}", connect_args={"check_same_thread": False})
        Base.metadata.create_all(cls.test_engine)
        cls.resources.enter_context(patch.object(backend_module, 'engine', cls.test_engine))
        sessions = sessionmaker(bind=cls.test_engine)
        def isolated_db():
            with sessions() as session:
                yield session
        app.dependency_overrides[get_db] = isolated_db
        folders = {}
        for name, attribute in [('originals', 'ORIGINALS_DIR'), ('annotated', 'ANNOTATED_DIR'), ('frames', 'FRAMES_DIR')]:
            folder = temporary / name
            folder.mkdir()
            folders[name] = folder
            cls.resources.enter_context(patch.object(backend_module, attribute, folder))
        cls.resources.enter_context(patch.object(backend_module, 'ALLOWED_STORAGE_FOLDERS', folders))
        cls.resources.enter_context(patch.object(workflow_module, 'ORIGINALS', folders['originals']))
        cls.client_ctx = TestClient(app)
        cls.client = cls.client_ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_ctx.__exit__(None, None, None)
        app.dependency_overrides.pop(get_db, None)
        cls.test_engine.dispose()
        cls.resources.close()

    def test_health_and_model_info(self):
        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertTrue(r_health.json()["database_connected"])

        r_info = self.client.get("/api/model/info")
        self.assertEqual(r_info.status_code, 200)
        self.assertEqual(len(r_info.json()["classes"]), 4)
        metadata = r_info.json()
        if metadata["model_loaded"]:
            detector = backend_module.resolve_detector()
            self.assertEqual(metadata["checkpoint_bytes"], detector.weights_path.stat().st_size)
            self.assertGreater(metadata["parameter_count"], 0)
        else:
            self.assertIsNone(metadata["checkpoint_bytes"])
            self.assertIsNone(metadata["parameter_count"])

    def test_confirmed_pothole_updates_current_priority_and_survives_a_draft(self):
        import cv2
        import numpy as np
        from sqlalchemy.orm import Session
        from backend.models import ConfirmedPriority

        name = "missed-pothole.png"
        for directory in (backend_module.ORIGINALS_DIR, backend_module.ANNOTATED_DIR):
            self.assertTrue(cv2.imwrite(str(directory / name), np.zeros((100, 100, 3), np.uint8)))
        created = self.client.post("/api/inspections", json={
            "original_filename": name, "annotated_filename": name, "model_version": "fixture",
            "conf_threshold": 0.25, "inference_time_ms": 0, "image_width": 100, "image_height": 100,
            "review_candidates": [{"class_id": 2, "class_name": "D20", "description": "Alligator crack",
                "confidence": .2, "area_ratio": .04, "bbox_xyxy": [10, 10, 30, 30]}],
        })
        self.assertEqual(created.status_code, 201, created.text)
        inspection_id = created.json()["id"]
        path = f"/api/inspections/{inspection_id}"
        self.addCleanup(self.client.delete, path)
        self.assertEqual(created.json()["priority_label"], "None Detected")
        snapshot = self.client.get(path).json()["photo_assessment"]
        self.assertEqual(snapshot["status"], "possible")
        self.assertEqual(snapshot["repairs"][0]["condition"], "Interconnected cracking")
        review = {"reviewer": "Inspector", "reviewed": True,
                  "annotations": [{"class_id": 3, "bbox_xyxy": [10, 10, 25, 30]}]}
        def save(revision, **changes):
            review.update(changes, revision=revision)
            response = self.client.put(path + "/review", json=review)
            self.assertEqual(response.status_code, 200, response.text)
        def assert_decision(label, revision):
            record = self.client.get(path).json()
            self.assertEqual(record["priority_label"], label)
            self.assertEqual(record["priority_review_revision"], revision)
            self.assertEqual(record["model_priority_label"], "None Detected")
            self.assertEqual(record["detections"], [])
            filtered = self.client.get("/api/inspections", params={"priority": label}).json()
            self.assertIn(inspection_id, [row["id"] for row in filtered])
            former = self.client.get("/api/inspections", params={"priority": "None Detected"}).json()
            self.assertNotIn(inspection_id, [row["id"] for row in former])
            summary = self.client.get("/api/analytics/summary").json()
            self.assertEqual(summary["priority_breakdown"][label], 1)
            recent = next(row for row in summary["recent_inspections"] if row["id"] == inspection_id)
            self.assertEqual(recent["priority_label"], label)
            maintenance = self.client.get("/api/maintenance").json()["items"]
            row = next(row for row in maintenance if row["inspection_id"] == inspection_id)
            self.assertEqual(row["confirmed_priority_label"], label)

        save(0)
        confirmed = self.client.get(path + "/review").json()
        self.assertEqual([r["condition"] for r in confirmed["repair_options"]], ["Pothole"])
        self.assertEqual(self.client.get(path).json()["photo_assessment"], snapshot)
        assert_decision("Medium", 1)
        save(1, verified_priority="Urgent review", priority_reason="Inspector verified")
        save(2, reviewed=False, verified_priority="", annotations=[])
        assert_decision("Urgent review", 2)

        # Simulate an existing installation with review history predating the new table.
        with Session(self.test_engine) as db, db.begin():
            db.query(ConfirmedPriority).filter_by(inspection_id=inspection_id).delete()
        for _ in range(2):
            with Session(self.test_engine) as db, db.begin():
                workflow_module.restore_confirmed_priorities(db)
        assert_decision("Urgent review", 2)

    def test_reject_invalid_upload(self):
        res = self.client.post(
            "/api/detect",
            files={"file": ("bad.txt", b"not an image", "text/plain")},
        )
        self.assertEqual(res.status_code, 400)

        res_empty = self.client.post(
            "/api/detect",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )
        self.assertEqual(res_empty.status_code, 400)

    def test_surface_only_upload_and_saved_report_share_the_same_evidence(self):
        import cv2
        import numpy as np
        from unittest.mock import Mock

        image = np.zeros((120,180,3), np.uint8)
        ok, encoded = cv2.imencode(".png", image)
        self.assertTrue(ok)
        raw = dict(model_version="test", device="CPU", conf_threshold=.25, iou_threshold=.45,
                   image_width=180, image_height=120, inference_time_ms=1, total_detections=0,
                   detections=[], class_counts={}, analysis_size=640)
        detector = Mock()
        detector.inspect_photo.return_value = raw, image.copy(), [], None
        surface = [{"kind":"water_filled_pothole","confidence":.68,"bbox_xyxy":[20,30,80,70]}]
        with patch.object(backend_module, "resolve_detector", return_value=detector), \
             patch.object(backend_module, "surface_findings", return_value=surface):
            upload = self.client.post("/api/detect", files={"file":("road.png",encoded.tobytes(),"image/png")})
        self.assertEqual(upload.status_code, 200, upload.text)
        data = upload.json()
        self.assertEqual(data["photo_assessment"]["source"], "surface")
        self.assertEqual(data["prioritisation"]["priority_label"], "Pending field review")
        created = self.client.post("/api/inspections", json=data)
        self.assertEqual(created.status_code, 201, created.text)
        path = f"/api/inspections/{created.json()['id']}"
        self.addCleanup(self.client.delete, path)
        self.assertEqual(self.client.get(path).json()["photo_assessment"], data["photo_assessment"])
        changed = self.client.patch(path, json={"road_importance":"highway"}).json()
        self.assertEqual(changed["priority_label"], "Pending field review")
        self.assertEqual(changed["total_detections"], 0)

    def test_full_detect_save_retrieve_delete_flow(self):
        sample_img = next(
            (PROJECT_ROOT / "dataset" / "roadsense_yolo" / "images" / "test").glob("*.jpg")
        )
        with sample_img.open("rb") as f:
            r_det = self.client.post(
                "/api/detect",
                files={"file": (sample_img.name, f, "image/jpeg")},
                data={"conf_threshold": "0.25", "iou_threshold": "0.45", "road_importance": "arterial"},
            )
        self.assertEqual(r_det.status_code, 200)
        det_data = r_det.json()
        self.assertIn("annotated_image_url", det_data)
        self.assertIn("prioritisation", det_data)

        # Fetch annotated file via API
        r_file = self.client.get(det_data["annotated_image_url"])
        self.assertEqual(r_file.status_code, 200)

        # Save inspection
        r_save = self.client.post(
            "/api/inspections",
            json={
                "original_filename": det_data["original_filename"],
                "annotated_filename": det_data["annotated_filename"],
                "model_version": det_data["model_version"],
                "conf_threshold": det_data["conf_threshold"],
                "inference_time_ms": det_data["inference_time_ms"],
                "image_width": det_data["image_width"],
                "image_height": det_data["image_height"],
                "location_source": "user_provided",
                "location_name": "Integration Test Road",
                "road_importance": "arterial",
                "priority_label": det_data["prioritisation"]["priority_label"],
                "priority_score": det_data["prioritisation"]["decision_support_score"],
                "detections": det_data["detections"],
                "review_candidates": det_data["review_candidates"],
            },
        )
        self.assertEqual(r_save.status_code, 201)
        saved_id = r_save.json()["id"]

        # Retrieve & update
        r_get = self.client.get(f"/api/inspections/{saved_id}")
        self.assertEqual(r_get.status_code, 200)
        self.assertEqual(r_get.json()["location_name"], "Integration Test Road")
        self.assertEqual(r_get.json()["photo_assessment"], det_data["photo_assessment"])

        r_patch = self.client.patch(
            f"/api/inspections/{saved_id}",
            json={"status": "reviewed", "notes": "Verified by integration test"},
        )
        self.assertEqual(r_patch.status_code, 200)
        self.assertEqual(r_patch.json()["status"], "reviewed")

        # Clean up test record
        r_del = self.client.delete(f"/api/inspections/{saved_id}")
        self.assertEqual(r_del.status_code, 204)


if __name__ == "__main__":
    unittest.main()
