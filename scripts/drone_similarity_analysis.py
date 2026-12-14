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

def calculate_ssim(a, b):

    a = a.astype(np.float64)
    b = b.astype(np.float64)

    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)

    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a2 = cv2.GaussianBlur(a*a, (11, 11), 1.5) - mu_a2
    sigma_b2 = cv2.GaussianBlur(b*b, (11, 11), 1.5) - mu_b2
    sigma_ab = cv2.GaussianBlur(a*b, (11, 11), 1.5) - mu_ab

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    result = ((2*mu_ab+c1)*(2*sigma_ab+c2)) / (
        (mu_a2+mu_b2+c1)*(sigma_a2+sigma_b2+c2)
    )

    return result.mean()

orb = cv2.ORB_create(nfeatures=1000)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

for a, b in pairs:

    name_a = f"China_Drone_China_Drone_{a}.jpg"
    name_b = f"China_Drone_China_Drone_{b}.jpg"

    paths = []

    for name in [name_a, name_b]:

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

    img_a = cv2.imread(str(paths[0]))
    img_b = cv2.imread(str(paths[1]))

    gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)

    difference = cv2.absdiff(gray_a, gray_b)
    mae = difference.mean()

    ssim = calculate_ssim(gray_a, gray_b)

    kp_a, des_a = orb.detectAndCompute(gray_a, None)
    kp_b, des_b = orb.detectAndCompute(gray_b, None)

    matches = matcher.match(des_a, des_b) if des_a is not None and des_b is not None else []

    matches = sorted(matches, key=lambda x: x.distance)
    good_matches = [m for m in matches if m.distance < 50]

    print("\nPAIR:", a, "vs", b)
    print("SSIM:", round(float(ssim), 4))
    print("Mean pixel difference:", round(float(mae), 2))
    print("ORB keypoints:", len(kp_a), len(kp_b))
    print("ORB good matches:", len(good_matches))
