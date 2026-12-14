"""Offline whole-photo road observation using CLIP and explicit comparison scenes."""
import hashlib
import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models/pretrained/ViT-B-32.pt"
SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
URL = f"https://openaipublic.azureedge.net/clip/models/{SHA256}/ViT-B-32.pt"
HEAD = ROOT / "config/road_scene_head.json"
PROMPTS = {
    "damaged": [
        "A photograph of a badly damaged road with potholes and broken pavement.",
        "A rough deteriorated street with deep ruts, loose chunks and missing road surface.",
        "A road in disrepair with widespread cracks and crumbling asphalt.",
        "An overhead view of a badly broken road with uneven patches, exposed earth and potholes.",
    ],
    "ponding": [
        "A road covered in large pools of standing water.",
        "A flooded street with waterlogged sections and muddy puddles.",
        "Potholes filled with rainwater along a road.",
        "An aerial view of standing water and muddy pools across a damaged roadway.",
    ],
    "intact": [
        "An ordinary street with a smooth intact road surface in good condition.",
        "A well maintained asphalt road with traffic and no visible damage.",
        "An undamaged paved road seen from above.",
    ],
    "wet": [
        "An intact smooth asphalt road glistening after rain.",
        "A wet but well maintained street with reflections on the pavement.",
    ],
    "unpaved": [
        "An ordinary unpaved gravel road with an even surface.",
        "A maintained dirt road with loose gravel.",
    ],
    "other": [
        "A photograph indoors, with no road visible.",
        "A portrait of a person or animal.",
        "A landscape of fields, buildings or water without a visible road surface.",
        "An illustration, screenshot of text or document.",
    ],
}


class RoadSceneModel:
    def __init__(self, path, device):
        import clip
        with Path(path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
                raise ValueError("Unexpected CLIP checkpoint checksum")
        self.device = device
        self.model, self.preprocess = clip.load(str(path), device=device)
        with torch.inference_mode():
            groups = []
            for prompts in PROMPTS.values():
                vectors = self.model.encode_text(clip.tokenize(prompts).to(device)).float()
                groups.append(F.normalize(vectors).mean(dim=0))
            self.text_vectors = F.normalize(torch.stack(groups))

    @torch.inference_mode()
    def embeddings(self, images):
        # Preserve the full field of view, including the foreground and shoulders.
        views = [self.preprocess(ImageOps.pad(im.convert("RGB"), (224, 224),
                 method=Image.Resampling.BICUBIC, color=(123, 117, 104))) for im in images]
        return F.normalize(self.model.encode_image(torch.stack(views).to(self.device)).float())

    def features(self, images):
        vectors = self.embeddings([view for image in images for view in scene_views(image)])
        views = vectors.reshape(len(images), 5, -1)
        features = torch.cat([views[:, 0], F.normalize(views[:, 1:].mean(dim=1))], dim=1)
        similarities = (views @ self.text_vectors.T).cpu().numpy()
        return features.cpu().numpy(), similarities


def scene_views(image):
    """Whole frame and four overlapping regions, covering roads at different positions."""
    w, h = image.size
    cw, ch = max(1, round(w * .65)), max(1, round(h * .65))
    return [image] + [image.crop((x, y, x + cw, y + ch))
                      for y in (0, h - ch) for x in (0, w - cw)]


@lru_cache(maxsize=1)
def load_scene_model():
    if not CHECKPOINT.is_file():
        return None

    requested = os.getenv("ROADSENSE_DEVICE", "auto")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    if device.isdigit():
        device = f"cuda:{device}"
    try:
        return RoadSceneModel(CHECKPOINT, device)
    except (ImportError, OSError, RuntimeError, ValueError):
        logging.getLogger(__name__).exception("Road scene model unavailable")
        return None


@lru_cache(maxsize=1)
def load_head():
    if not HEAD.is_file():
        return None
    try:
        head = json.loads(HEAD.read_text(encoding="utf-8"))
        weights = np.asarray(head["weights"], dtype=np.float32)
        if weights.shape != (1024,) or not np.isfinite(weights).all():
            raise ValueError("Invalid scene classifier weights")
        return head["version"], weights, head["bias"], head["threshold"]
    except (OSError, KeyError, ValueError, TypeError):
        logging.getLogger(__name__).exception("Road scene classifier unavailable")
        return None


def observe_scene(image_bgr):
    head = load_head()
    if head is None or min(image_bgr.shape[:2]) < 96 or image_bgr.std() < 4:
        return None
    model = load_scene_model()
    if model is None:
        return None
    version, weights, bias, threshold = head
    features, similarities = model.features([Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))])
    logit = float(features[0] @ weights + bias)
    scores = similarities[0]
    road_visible = scores[0, :-1].max() > scores[0, -1]
    # Text comparisons provide a second check against intact wet asphalt, gravel and unrelated images.
    votes = int(np.sum(scores[:, :2].max(axis=1) > scores[:, 2:].max(axis=1)))
    level = "none"
    if road_visible and votes >= 2 and logit >= 0:
        level = "strong" if logit >= threshold else "possible"
    elif road_visible and logit <= -threshold and votes == 0:
        level = "quiet"
    return {"model": version, "level": level}
