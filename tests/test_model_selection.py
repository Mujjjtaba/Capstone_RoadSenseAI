"""Explicit application checkpoint selection must not silently fall back."""
import importlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


class TestModelSelection(unittest.TestCase):
    def test_published_scores_available_without_a_local_run_and_never_assigned_to_a_partial_run(self):
        backend = importlib.import_module("backend.app")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config").mkdir()
            (root / "config/published_test_metrics.json").write_text(json.dumps({
                "grouped_split": {"split": "test", "overall": {"map50": 0.449608}}}))
            with patch.object(backend, "PROJECT_ROOT", root):
                published = backend.get_experiments()["runs"]["grouped_split"]
                self.assertEqual(published["source"], "published")
                self.assertEqual(published["test_metrics"]["overall"]["map50"], 0.449608)
                (root / "runs/grouped_split").mkdir(parents=True)
                pending = backend.get_experiments()["runs"]["grouped_split"]
                self.assertEqual(pending["source"], "local_run")
                self.assertNotIn("test_metrics", pending)
    def test_missing_explicit_checkpoint_does_not_load_baseline(self):
        backend = importlib.import_module("backend.app")
        with tempfile.TemporaryDirectory() as temporary:
            missing = str(Path(temporary) / "missing.pt")
            with patch.dict(os.environ, {"ROADSENSE_WEIGHTS": missing}), \
                 patch.object(backend, "detector_instance", None), \
                 patch.object(backend, "detector_load_error", None), \
                 patch.object(backend, "RoadDamageDetector") as detector:
                self.assertIsNone(backend.resolve_detector())
                detector.assert_not_called()
                self.assertIn("ROADSENSE_WEIGHTS", backend.detector_load_error)

    def test_relative_checkpoint_uses_project_root_and_explicit_version(self):
        backend = importlib.import_module("backend.app")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "best.pt").touch()
            fake = Mock()
            with patch.dict(os.environ, {"ROADSENSE_WEIGHTS": "best.pt", "ROADSENSE_MODEL_VERSION": "adapted-v1"}), \
                 patch.object(backend, "PROJECT_ROOT", root), \
                 patch.object(backend, "detector_instance", None), \
                 patch.object(backend, "detector_load_error", None), \
                 patch.object(backend, "RoadDamageDetector", return_value=fake) as detector:
                self.assertIs(backend.resolve_detector(), fake)
                self.assertEqual(detector.call_args.kwargs["weights_path"], root / "best.pt")
                self.assertEqual(detector.call_args.kwargs["model_version"], "adapted-v1")


if __name__ == "__main__":
    unittest.main()
