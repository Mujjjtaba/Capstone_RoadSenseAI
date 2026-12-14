import unittest

from backend.photo_assessment import assess_photo


def finding(code, score):
    return {"class_name": code, "confidence": score}


class PhotoAssessmentTests(unittest.TestCase):
    def test_scene_alert_does_not_invent_a_box(self):
        scene = {"model": "scene-test", "level": "strong"}
        result = assess_photo([], [], .25, scene)
        self.assertEqual((result.status, result.source, result.surface_findings), ("attention", "scene", []))
        self.assertEqual(assess_photo([], [], .25, {**scene,"level":"possible"}).status, "possible")

    def test_low_scene_score_preserves_a_localized_defect(self):
        result = assess_photo([finding("D40", .51)], [], .25, {"model":"scene-test","level":"none"})
        self.assertEqual((result.status,result.source), ("attention","boxes"))

    def test_detector_disagreement_keeps_candidate_visible(self):
        scene = {"model":"scene-test","level":"quiet"}
        self.assertEqual(assess_photo([finding("D00", .36)], [], .25, scene).status, "possible")
        self.assertEqual(assess_photo([finding("D00", .72)], [], .25, scene).status, "attention")

    def test_water_finding_survives_without_rdd_boxes(self):
        box = {"kind":"water_filled_pothole","confidence":.71,"bbox_xyxy":[5,8,90,120]}
        result = assess_photo([], [], .25, None, [box])
        self.assertEqual((result.status, result.source), ("attention","surface"))
        self.assertEqual(result.surface_findings[0].bbox_xyxy, box["bbox_xyxy"])
        self.assertEqual(result.repairs[0].condition, "Water-filled depression")

    def test_lowering_slider_does_not_promote_weak_boxes(self):
        result = assess_photo([finding("D40", .12)], [], .05)
        self.assertEqual(result.status, "possible")
        self.assertEqual(result.repairs[0].condition, "Pothole")

    def test_review_candidate_stays_tentative_at_high_threshold(self):
        result = assess_photo([], [finding("D20", .42)], .70)
        self.assertEqual(result.status, "possible")

    def test_empty_result_offers_no_automatic_treatment(self):
        result = assess_photo([], [], .25)
        self.assertEqual(result.status, "unassessed")
        self.assertEqual(result.repairs, [])

    def test_one_option_for_both_linear_cracks_and_no_weak_treatments(self):
        result = assess_photo([finding("D00", .73), finding("D10", .38), finding("D20", .14)], [], .1)
        self.assertEqual(result.status, "attention")
        self.assertEqual([r.condition for r in result.repairs], ["Isolated linear cracking"])
