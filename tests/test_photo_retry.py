import unittest
from unittest.mock import Mock

from ml.inference import RoadDamageDetector


def prediction(threshold, *scores):
    return ({"detections": [{"confidence": score} for score in scores],
             "inference_time_ms": 10, "conf_threshold": threshold}, object())


class PhotoRetryTests(unittest.TestCase):
    def test_normal_hit_keeps_original_result(self):
        detector = Mock()
        detector.predict_image.return_value = prediction(.25, .8)
        result, _, candidates, _ = RoadDamageDetector.inspect_photo(detector, None)
        self.assertEqual(result["analysis_size"], 640)
        self.assertFalse(candidates)
        detector.predict_image.assert_called_once()

    def test_retry_reapplies_original_cutoff_before_scoring(self):
        detector = Mock()
        detector.predict_image.side_effect = [prediction(.25), prediction(.1, .42, .15), prediction(.25, .42)]
        result, _, candidates, _ = RoadDamageDetector.inspect_photo(detector, None)
        self.assertEqual(result["detections"], [{"confidence": .42}])
        self.assertEqual(result["analysis_size"], 320)
        self.assertFalse(candidates)

    def test_weak_preview_stays_separate_from_saved_detections(self):
        detector = Mock()
        weak = prediction(.1, .2)
        detector.predict_image.side_effect = [prediction(.25), prediction(.1, .15), weak]
        result, _, candidates, preview = RoadDamageDetector.inspect_photo(detector, None)
        self.assertFalse(result["detections"])
        self.assertEqual(candidates, [{"confidence": .2}])
        self.assertIs(preview, weak[1])
