"""Conservative image-space associations; these are candidate tracks, not defect IDs."""


def box_iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def associate_frames(frames, threshold=0.5):
    """One-to-one, same-class IoU links only between adjacent sampled frames."""
    previous, next_id = [], 1
    tracks = {}
    for frame in frames:
        detections = frame["detections"]
        pairs = sorted(((box_iou(a["bbox_xyxy"], b["bbox_xyxy"]), i, j)
                        for i, a in enumerate(previous) for j, b in enumerate(detections)
                        if a["class_id"] == b["class_id"]), reverse=True)
        used_old, used_new = set(), set()
        for overlap, i, j in pairs:
            if overlap >= threshold and i not in used_old and j not in used_new:
                detections[j]["candidate_track_id"] = previous[i]["candidate_track_id"]
                used_old.add(i)
                used_new.add(j)
        for d in detections:
            if "candidate_track_id" not in d:
                d["candidate_track_id"] = next_id
                next_id += 1
            tid = d["candidate_track_id"]
            tracks.setdefault(tid, {"candidate_track_id": tid, "class_name": d["class_name"],
                                   "first_timestamp_sec": frame["timestamp_sec"], "observations": 0})
            tracks[tid]["last_timestamp_sec"] = frame["timestamp_sec"]
            tracks[tid]["observations"] += 1
        previous = detections
    return list(tracks.values())
