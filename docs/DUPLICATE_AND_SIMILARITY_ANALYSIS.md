# Duplicate and Similarity Analysis

## 1. Perceptual Hashing Screening
Perceptual hashing (pHash) was used to screen for visually similar images across splits without being pixel-identical:
- **1,621** total candidate pairs found.
- **543** candidate pairs crossed train/val/test boundaries (`Train–Test: 263`, `Train–Val: 251`, `Val–Test: 29`), with Hamming distances `0` (25), `2` (100), `4` (154), and `6` (264).
- Perceptual hashing is a screening step only; similar asphalt textures can produce low Hamming distances between distinct scenes.

## 2. Geometric Verification (Feature Matching + RANSAC)
All **543** cross-split candidates were evaluated using local feature matching, ratio testing, and RANSAC geometric consistency:
- Relaxed criterion ($\ge 30$ inliers, $\ge 0.50$ inlier ratio): **345** candidates.
- Strict criterion ($\ge 100$ inliers, $\ge 0.80$ inlier ratio): **213** strict candidate relationships (`China MotorBike: 100`, `China Drone: 53`, `Norway: 25`, `Japan: 13`, `India: 10`, `Czech: 9`, `United States: 3`).

> These 213 relationships represent strong geometric visual correspondence under our thresholds—not proof of exact duplicates or consecutive video frames.

## 3. Similarity-Group Construction & Split Simulation
Using NetworkX connected components over the 213 strict edges:
- **129** connected components involving **325** images (88 pairs, 24 triples, 9 quads, 7 groups of 5, 1 group of 6).
- All 129 components remained strictly within individual country subsets.
- Majority-vote assignment (tie-break: `train > val > test`) moved **145** images, producing `dataset/roadsense_yolo_grouped` with **0 cross-split groups**.
- This reduces cross-split similarity leakage risk but does not guarantee elimination of all possible forms of data leakage.
