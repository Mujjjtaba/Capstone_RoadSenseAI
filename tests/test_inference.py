"""Model inference unit tests for RoadSense AI."""
import unittest
from pathlib import Path
import cv2
import torch

from ml.inference import RoadDamageDetector

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def find_trained_weights() -> Path | None:
    for rel in [
        "runs/grouped_split/weights/best.pt",
        "runs/random_split/weights/best.pt",
    ]:
        p = PROJECT_ROOT / rel
        if p.exists():
            return p
    return None


class TestRoadDamageInference(unittest.TestCase):
    def setUp(self):
        self.weights = find_trained_weights()
        if self.weights is None:
            self.skipTest("No trained checkpoint available yet.")
        self.sample_img_path = next(
            (PROJECT_ROOT / "dataset" / "roadsense_yolo" / "images" / "test").glob("*.jpg")
        )
        self.image_bgr = cv2.imread(str(self.sample_img_path))
        self.assertIsNotNone(self.image_bgr)

    def test_cpu_inference_fallback(self):
        detector = RoadDamageDetector(self.weights, device="cpu", model_version="test-cpu")
        self.assertEqual(detector.class_names, {0: "D00", 1: "D10", 2: "D20", 3: "D40"})
        self.assertEqual(detector.architecture, "YOLOv8n (Ultralytics)")
        payload, annotated = detector.predict_image(self.image_bgr, conf_threshold=0.25)
        self.assertEqual(annotated.shape, self.image_bgr.shape)
        self.assertGreaterEqual(payload["inference_time_ms"], 0.0)
        self.assertIsInstance(payload["detections"], list)

    def test_gpu_inference_if_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        detector = RoadDamageDetector(self.weights, device="0", model_version="test-gpu")
        payload, annotated = detector.predict_image(self.image_bgr, conf_threshold=0.25)
        self.assertEqual(annotated.shape, self.image_bgr.shape)
        self.assertIn("RTX", detector.active_device_name)


if __name__ == "__main__":
    unittest.main()
