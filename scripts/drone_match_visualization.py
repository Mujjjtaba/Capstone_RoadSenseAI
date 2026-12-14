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
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

panels = []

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

    img_a = cv2.imread(str(paths[0]))
    img_b = cv2.imread(str(paths[1]))

    gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)

    kp_a, des_a = orb.detectAndCompute(gray_a, None)
    kp_b, des_b = orb.detectAndCompute(gray_b, None)

    knn = matcher.knnMatch(des_a, des_b, k=2)

    good = [
        m for m, n in knn
        if m.distance < 0.75 * n.distance
    ]

    src = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)

    inlier_matches = [
        m for m, keep in zip(good, mask.ravel()) if keep
    ]

    visual = cv2.drawMatches(
        img_a, kp_a,
        img_b, kp_b,
        inlier_matches[:100],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    cv2.putText(
        visual,
        f"{a} vs {b} | Inliers: {len(inlier_matches)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    panels.append(cv2.resize(visual, (1024, 280)))

sheet = np.vstack(panels)

out = Path("dataset/roadsense_yolo/drone_geometric_matches.jpg")
cv2.imwrite(str(out), sheet)

print("Saved:", out.resolve())
