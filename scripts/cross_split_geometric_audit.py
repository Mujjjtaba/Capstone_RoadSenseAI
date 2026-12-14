from pathlib import Path
import pandas as pd
import cv2
import numpy as np

root = Path("dataset/roadsense_yolo")
images = root / "images"

candidates = pd.read_csv(
    root / "near_duplicate_candidates.csv"
)

candidates = candidates[
    candidates["Split A"] != candidates["Split B"]
].copy()

orb = cv2.ORB_create(nfeatures=1500)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

cache = {}

def load_features(split, name):

    key = (split, name)

    if key not in cache:

        path = images / split / name
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if img is None:
            cache[key] = None
        else:
            cache[key] = orb.detectAndCompute(img, None)

    return cache[key]

results = []

for i, row in enumerate(candidates.itertuples(index=False)):

    a = load_features(row[0], row[1])
    b = load_features(row[2], row[3])

    good_count = 0
    inliers = 0
    ratio = 0.0

    if a is not None and b is not None:

        kp_a, des_a = a
        kp_b, des_b = b

        if des_a is not None and des_b is not None:

            knn = matcher.knnMatch(des_a, des_b, k=2)

            good = [
                m for m, n in knn
                if m.distance < 0.75 * n.distance
            ]

            good_count = len(good)

            if len(good) >= 8:

                src = np.float32([
                    kp_a[m.queryIdx].pt for m in good
                ]).reshape(-1, 1, 2)

                dst = np.float32([
                    kp_b[m.trainIdx].pt for m in good
                ]).reshape(-1, 1, 2)

                H, mask = cv2.findHomography(
                    src, dst, cv2.RANSAC, 5.0
                )

                if mask is not None:

                    inliers = int(mask.sum())
                    ratio = inliers / good_count

    results.append({
        "Split A": row[0],
        "Image A": row[1],
        "Split B": row[2],
        "Image B": row[3],
        "Hash Distance": row[4],
        "Feature Matches": good_count,
        "Geometric Inliers": inliers,
        "Inlier Ratio": round(ratio, 4)
    })

    if (i + 1) % 50 == 0:
        print("Verified:", i + 1, "/", len(candidates))

report = pd.DataFrame(results)

out = root / "geometric_duplicate_audit.csv"
report.to_csv(out, index=False)

print("\nGEOMETRIC AUDIT COMPLETED")
print("Candidate pairs:", len(report))
print("Strong geometric pairs:", len(report[
    (report["Geometric Inliers"] >= 30) &
    (report["Inlier Ratio"] >= 0.50)
]))

print("Report:", out.resolve())

print("\nTOP 20 MATCHES:")
print(
    report.sort_values(
        ["Geometric Inliers", "Inlier Ratio"],
        ascending=False
    ).head(20).to_string(index=False)
)
