# University Viva Preparation Guide — RoadSense AI

## 1. Core Project Pitch (60-Second Summary)
> "RoadSense AI is an end-to-end computer vision and full-stack web platform for multi-class road damage detection and maintenance prioritisation. Using the RDD2022 dataset across seven countries, we first audited and cleaned 38,385 images into a 4-class YOLO dataset of 30,943 images and 45,585 objects. Because conventional random splitting can allow visually similar frames from the same road or drone flight to cross train/test boundaries, we screened candidates with perceptual hashing and verified them with local feature matching and RANSAC to build a similarity-group-aware split. We trained YOLOv8n under identical hyperparameters on both splits plus a held-out-country cross-geographical experiment, and integrated the trained detector into a FastAPI + React + SQLite/PostgreSQL web application."

## 2. Likely Professor Questions & Honest Answers

### Q1: Why did you exclude 4,546 mixed images instead of just deleting the unselected labels?
**Answer:** If an image contains both `D00` (a target class) and `D44` or `Repair` (unselected classes) and we simply deleted the `D44` XML tags, the YOLO loss would treat those damaged road pixels as background. That teaches the model false negatives. Excluding mixed images keeps supervision clean for a controlled 4-class experiment.

### Q2: Why did you keep 11,724 empty images?
**Answer:** Empty `.txt` label files act as explicit negative samples (normal undamaged road surfaces), which helps reduce false-positive detections on clean asphalt.

### Q3: How did you detect near-duplicates without deleting unrelated road images?
**Answer:** We used a two-stage pipeline:
1. **Perceptual hashing (pHash)** with Hamming distance $\le 6$ as a fast screening step (543 cross-split candidate pairs).
2. **Local feature matching + ratio test + RANSAC geometric verification** requiring $\ge 100$ inliers and $\ge 0.80$ inlier ratio (213 strict relationships), then grouped them via NetworkX connected components (129 groups, 325 images).
We explicitly state these are strong geometric candidates under our threshold, not proof of identical scenes, and grouping reduces—but does not eliminate—all possible leakage.

### Q4: Did you train YOLOv8n from scratch?
**Answer:** No, we used **transfer learning** starting from COCO-pretrained `yolov8n.pt` weights and fine-tuned all detection layers to our 4 road-damage classes (`D00`, `D10`, `D20`, `D40`).

### Q5: Does your model predict damage severity or repair urgency?
**Answer:** No. RDD2022 only provides bounding boxes and class labels (`D00`, `D10`, `D20`, `D40`). Model confidence is detector certainty, not physical severity. Our maintenance priority label (`Low`, `Medium`, `High`, `Urgent review`) is a separate, transparent rule-based decision-support score combining defect category weights, defect count, bounding-box area ratio, and road importance.

### Q6: Why is `D40` (pothole) recall/AP lower than `D20` or `D10`?
**Answer:** `D40` is the smallest class in the dataset (11.7% of objects vs 51.4% for `D00`), and potholes often appear as small, irregular shapes at distance, making them harder to localise at $640\times 640$ resolution.
