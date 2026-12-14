"""Interpret the four supported photo detections and suggest conditional asphalt repairs."""
from typing import Literal

from pydantic import BaseModel, Field


class RepairOption(BaseModel):
    condition: str
    inspect: str
    treatment: str
    materials: str


class SurfaceFinding(BaseModel):
    kind: str
    confidence: float = Field(ge=0, le=1)
    bbox_xyxy: list[float] = Field(min_length=4, max_length=4)


class PhotoAssessment(BaseModel):
    status: Literal["attention", "possible", "unassessed"]
    title: str
    evidence: str
    repairs: list[RepairOption]
    source: Literal["boxes", "surface", "scene", "none"] = "boxes"
    scene_model: str | None = None
    surface_findings: list[SurfaceFinding] = Field(default_factory=list)


# The default operating threshold is also the floor for an affirmative answer when
# the user lowers the detection slider to explore weak predictions.
ATTENTION_FLOOR = 0.25

POTHOLE = RepairOption(
    condition="Pothole",
    inspect="Confirm a cavity in asphalt. If water covers it, check depth, drainage and the exposed base on site.",
    treatment="For a lasting patch, remove loose material to sound edges, repair any failed base and compact the replacement in layers.",
    materials="Use locally specified hot-mix asphalt for a permanent patch. An approved cold patch can provide a temporary repair when hot mix is unavailable.",
)
FATIGUE = RepairOption(
    condition="Interconnected cracking",
    inspect="Check whether connected cracks form a wheel-path pattern. Check for movement, moisture and loss of support beneath the asphalt.",
    treatment="Where the base has failed, remove the affected pavement, restore support and place a full-depth patch. Widespread failure needs a pavement rehabilitation assessment.",
    materials="For a localized base failure, use compacted granular base where replacement is needed and the specified asphalt mix above it.",
)
LINEAR = RepairOption(
    condition="Isolated linear cracking",
    inspect="Check crack width, seasonal movement and edge condition. Verify that the surrounding asphalt is sound.",
    treatment="For an isolated working crack, clean and dry the opening and seal it. Interconnected or displaced sections need a separate assessment.",
    materials="Use a flexible asphalt crack sealant rated for the local climate and expected movement.",
)
SURFACE = RepairOption(
    condition="Deteriorated road surface",
    inspect="Identify the pavement material. Check the depth and extent of loose surface, drainage and base condition.",
    treatment="On asphalt with sound support, remove loose material and consider milling and resurfacing. Repair isolated base failures before an overlay.",
    materials="For confirmed asphalt surface loss, use a locally specified asphalt overlay and compatible tack coat. Select thickness after measuring the affected layer.",
)
WATER = RepairOption(
    condition="Water-filled depression",
    inspect="Check drainage and inspect the surface after the water recedes. A photo cannot establish the cavity depth.",
    treatment="Restore drainage first. If inspection confirms missing asphalt, clean the cavity, repair any failed base and compact a patch.",
    materials="For a confirmed asphalt cavity, use the specified hot-mix asphalt. If the surface is intact, select drainage work after checking the outlet and road profile.",
)
SITE_CHECK = RepairOption(
    condition="If the surface problem is confirmed",
    inspect="Check the photographed stretch at street level. Record the pavement type, loose or missing material, and whether water remains after rain.",
    treatment="If water covers intact pavement, check the outlet and road profile. For confirmed loss of asphalt, measure the affected depth and check the base before patching or resurfacing.",
    materials="For a confirmed asphalt cavity with sound support, consider compacted hot-mix asphalt. A drainage problem needs a site-specific drainage repair.",
)
ACCESS = RepairOption(
    condition="Possible open access chamber",
    inspect="Ask the road authority or utility owner to verify the opening and secure the site.",
    treatment="Have the asset owner inspect the frame and install a correctly seated replacement cover.",
    materials="Match the owner's frame, dimensions, locking system and traffic load rating.",
)
REPAIR_BY_CLASS = {"D00": LINEAR, "D10": LINEAR, "D20": FATIGUE, "D40": POTHOLE}
SURFACE_OPTIONS = {"cracks": LINEAR, "damaged_asphalt": SURFACE, "open_manhole": ACCESS,
                   "pothole": POTHOLE, "water_filled_pothole": WATER}
NAMES = {"D00": "longitudinal crack", "D10": "transverse crack", "D20": "interconnected cracking", "D40": "pothole"}


def repair_options(codes) -> list[RepairOption]:
    options = []
    for code in codes:
        option = REPAIR_BY_CLASS[code]
        if option not in options:
            options.append(option)
    return options


def assess_photo(detections, candidates, threshold: float, scene=None, surface=()) -> PhotoAssessment:
    accepted = [d for d in detections if d["class_name"] in NAMES and d["confidence"] >= max(ATTENTION_FLOOR, threshold)]
    evidence = accepted or [d for d in [*detections, *candidates] if d["class_name"] in NAMES]
    version = scene["model"] if scene else None
    if surface:
        best = max(surface, key=lambda d: d["confidence"])
        options = [SURFACE_OPTIONS[d["kind"]] for d in surface]
        options.extend(repair_options(d["class_name"] for d in accepted))
        return PhotoAssessment(
            status="attention", source="surface", scene_model=version, surface_findings=list(surface),
            title="Yes — visible damage needs attention",
            evidence=f'The surface detector marked {best["kind"].replace("_", " ")} (model score {best["confidence"]:.2f}). Inspect the marked area before selecting a repair.',
            repairs=list({opt.condition: opt for opt in options}.values()),
        )
    if accepted and scene and scene["level"] == "quiet" and max(d["confidence"] for d in accepted) < .50:
        return PhotoAssessment(
            status="possible", source="boxes", scene_model=version, title="Possible damage — check the marked area",
            evidence="The box detector flagged a defect, but the whole-photo model found little evidence of a wider surface problem. Inspect the marked area for localized damage.",
            repairs=repair_options(d["class_name"] for d in accepted),
        )
    if not accepted and scene and scene["level"] in {"possible", "strong"}:
        strong = scene["level"] == "strong"
        detail = "The whole-photo classifier found a surface pattern associated with damaged or waterlogged roads."
        if evidence:
            best = max(evidence, key=lambda d: d["confidence"])
            detail += f' The box detector also suggested {NAMES[best["class_name"]]} at a lower confidence.'
        return PhotoAssessment(
            status="attention" if strong else "possible", source="scene", scene_model=version,
            title="Yes — the road surface needs inspection" if strong else "Possible surface problem — check this road",
            evidence=detail + " Verify the pavement and drainage on site.", repairs=[SITE_CHECK],
        )
    if not evidence:
        return PhotoAssessment(
            status="unassessed", title="Unable to assess from this photo", source="none", scene_model=version,
            evidence="The detector found no supported crack or pothole. Standing water, eroded surfaces and damage seen from above can be missed. Inspect the surface or take a closer street-level photo before choosing a repair.",
            repairs=[],
        )
    ranked = sorted(evidence, key=lambda d: d["confidence"], reverse=True)
    best = ranked[0]
    finding = f'{NAMES[best["class_name"]]} (model score {best["confidence"]:.2f})'
    return PhotoAssessment(
        scene_model=version,
        status="attention" if accepted else "possible",
        title="Yes — visible damage detected" if accepted else "Possible damage — inspect this area",
        evidence=f"The strongest detection is {finding}. Verify the marked area on site."
        if accepted else f"The strongest candidate is {finding}. Check the surface before selecting a treatment.",
        repairs=repair_options(d["class_name"] for d in ranked),
    )
