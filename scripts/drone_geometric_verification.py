from pathlib import Path
import cv2
import numpy as np

root = Path("dataset/roadsense_yolo/images")

pairs = [
    ("000057", "001773"),
    ("002132", "000062"),
    ("000558", "000645"),
    ("000175", "000006")
]

orb = cv2.ORB_create(nfeatures=2000)

for a, b in pairs:

    paths = []

    for number in [a, b]:

        name = f"China_Drone_China_Drone_{number}.jpg"
        found = None

        for split in ["train", "val", "test"]:

            candidate = root / split / name

            if candidate.exists():
                found = candidate
                break

        paths.append(found)

    if None in paths:
        print("Missing pair:", a, b)
        continue

    img_a = cv2.imread(str(paths[0]), cv2.IMREAD_GRAYSCALE)
    img_b = cv2.imread(str(paths[1]), cv2.IMREAD_GRAYSCALE)

    kp_a, des_a = orb.detectAndCompute(img_a, None)
    kp_b, des_b = orb.detectAndCompute(img_b, None)

    if des_a is None or des_b is None:
        print("No descriptors:", a, b)
        continue

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    knn = matcher.knnMatch(des_a, des_b, k=2)

    good = [
        m for m, n in knn
        if m.distance < 0.75 * n.distance
    ]

    inliers = 0
    inlier_ratio = 0.0

    if len(good) >= 4:

        src = np.float32([
            kp_a[m.queryIdx].pt for m in good
        ]).reshape(-1, 1, 2)

        dst = np.float32([
            kp_b[m.trainIdx].pt for m in good
        ]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(
            src,
            dst,
            cv2.RANSAC,
            5.0
        )

        if mask is not None:

            inliers = int(mask.sum())
            inlier_ratio = inliers / len(good)

    print("\nPAIR:", a, "vs", b)
    print("Ratio-test matches:", len(good))
    print("Geometric inliers:", inliers)
    print("Inlier ratio:", round(inlier_ratio, 4))
