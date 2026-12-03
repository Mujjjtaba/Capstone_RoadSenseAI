"""
Transparent rule-based Maintenance Prioritisation (Decision-Support) for RoadSense AI.

IMPORTANT RESEARCH & ENGINEERING DISCLAIMER:
The RDD2022 dataset provides bounding-box labels for 4 road-damage categories (D00, D10, D20, D40).
It does NOT provide ground-truth severity, repair urgency, traffic load, or structural safety labels.
Therefore, this module provides a transparent, configurable DECISION-SUPPORT score based on:
  - Damage category weight (e.g., potholes/alligator cracks weighted higher than single linear cracks)
  - Number of detected defects
  - Estimated defect area ratio relative to image area
  - Optional human-supplied context (road importance, human severity override)

Model confidence is NEVER treated as damage severity.
All outputs must be reviewed by a qualified road engineer before maintenance decisions.
"""
from dataclasses import dataclass, asdict
from typing import Optional


DEFAULT_CATEGORY_WEIGHTS = {
    "D00": 1.0,  # Longitudinal crack
    "D10": 1.2,  # Transverse crack
    "D20": 2.0,  # Alligator crack (network cracking)
    "D40": 3.0,  # Pothole
}

ROAD_IMPORTANCE_MULTIPLIERS = {
    "local": 1.0,
    "collector": 1.2,
    "arterial": 1.4,
    "highway": 1.6,
}


@dataclass
class PrioritisationResult:
    priority_label: str
    decision_support_score: float
    factors: dict
    disclaimer: str = (
        "Decision-support score only (rule-based, not engineering-validated). "
        "Human inspection is required before scheduling road maintenance."
    )

    def to_dict(self) -> dict:
        return asdict(self)


def compute_maintenance_priority(
    detections: list[dict],
    road_importance: str = "local",
    human_severity_override: Optional[str] = None,
) -> PrioritisationResult:
    """
    Compute a transparent rule-based maintenance priority label from detections.

    Each detection dict should contain:
      - 'class_name': str (e.g. 'D00', 'D10', 'D20', 'D40')
      - 'area_ratio': float (bounding-box area / image area, in [0, 1])
    """
    if not detections:
        return PrioritisationResult(
            priority_label=human_severity_override if human_severity_override in {"Low", "Medium", "High", "Urgent review"} else "None Detected",
            decision_support_score=0.0,
            factors={
                "defect_count": 0,
                "weighted_category_sum": 0.0,
                "total_area_ratio": 0.0,
                "road_importance": road_importance,
                "road_multiplier": ROAD_IMPORTANCE_MULTIPLIERS.get(road_importance, 1.0),
                "human_severity_override": human_severity_override,
            },
            disclaimer=(
                "No defects were detected above the confidence threshold. "
                "Verify visually (try lowering confidence or checking for out-of-distribution road conditions) "
                "before assuming the road is undamaged."
            ),
        )

    weighted_sum = 0.0
    total_area_ratio = 0.0
    for det in detections:
        cls_name = det.get("class_name", "D00")
        area_ratio = float(det.get("area_ratio", 0.0))
        weight = DEFAULT_CATEGORY_WEIGHTS.get(cls_name, 1.0)
        weighted_sum += weight
        total_area_ratio += max(0.0, min(1.0, area_ratio))

    road_mult = ROAD_IMPORTANCE_MULTIPLIERS.get(road_importance.lower(), 1.0)
    # Area contribution: scale normalized area ratio (e.g., 0.10 = 10% of frame) into 0-5 range
    area_factor = min(5.0, total_area_ratio * 25.0)
    raw_score = (weighted_sum + area_factor) * road_mult
    score = round(raw_score, 2)

    if human_severity_override in {"Low", "Medium", "High", "Urgent review"}:
        label = human_severity_override
    elif score >= 10.0 or any(d.get("class_name") == "D40" for d in detections) and len(detections) >= 3:
        label = "Urgent review"
    elif score >= 5.5:
        label = "High"
    elif score >= 2.5:
        label = "Medium"
    else:
        label = "Low"

    return PrioritisationResult(
        priority_label=label,
        decision_support_score=score,
        factors={
            "defect_count": len(detections),
            "weighted_category_sum": round(weighted_sum, 2),
            "total_area_ratio": round(total_area_ratio, 4),
            "area_factor": round(area_factor, 2),
            "road_importance": road_importance,
            "road_multiplier": road_mult,
            "human_severity_override": human_severity_override,
        },
    )
