# System & Research Limitations — RoadSense AI

1. **Four-Class Scope:** The models are trained only on `D00`, `D10`, `D20`, and `D40`. Other RDD2022 labels (`D43`, `D44`, `D50`, `Repair`, etc.) are not predicted, and mixed-annotation images were excluded from training.
2. **No Ground-Truth Severity or Urgency Labels:** RDD2022 does not contain structural severity, repair cost, or traffic-volume ground truth. Model confidence is **not** damage severity.
3. **Rule-Based Maintenance Prioritisation:** Priority labels (`Low`, `Medium`, `High`, `Urgent review`) are transparent decision-support heuristics, not clinically or engineering-validated safety predictions. Human inspection is mandatory before scheduling repairs.
4. **Class Imbalance:** `D00` accounts for 51.4% of training objects while `D40` (potholes) accounts for 11.7%, which can lead to lower recall on rarer or smaller potholes.
5. **Similarity Grouping Scope:** Perceptual hashing + RANSAC geometric verification (129 connected components, 325 images) reduces cross-split near-duplicate leakage risk but does not guarantee elimination of every form of visual correlation (e.g., same road corridor under different lighting).
6. **No Cross-Frame Video Tracking:** Video inspection samples frames independently and does not run persistent multi-object tracking; the same physical defect appearing in consecutive sampled frames is counted per frame.
7. **Location Metadata:** RDD2022 images do not provide reliable GPS metadata; location is recorded only when EXIF GPS exists or the user supplies it.
