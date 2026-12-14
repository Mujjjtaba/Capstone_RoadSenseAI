import pandas as pd
from pathlib import Path

p = Path("dataset/roadsense_yolo/geometric_duplicate_audit.csv")
df = pd.read_csv(p)

def get_country(name):

    if name.startswith("China_Drone_"):
        return "China_Drone"
    if name.startswith("China_MotorBike_"):
        return "China_MotorBike"
    if name.startswith("United_States_"):
        return "United_States"

    return name.split("_")[0]

df["Country"] = df["Image A"].apply(get_country)

print("\nCOUNTRY-WISE GEOMETRIC CANDIDATES")

summary = df.groupby("Country").agg(
    Candidate_Pairs=("Image A", "count"),
    Median_Inliers=("Geometric Inliers", "median"),
    Maximum_Inliers=("Geometric Inliers", "max")
)

print(summary.to_string())

print("\nTHRESHOLD SENSITIVITY")

for minimum_inliers, minimum_ratio in [
    (30, 0.50),
    (50, 0.70),
    (100, 0.80),
    (200, 0.90),
    (500, 0.95)
]:

    selected = df[
        (df["Geometric Inliers"] >= minimum_inliers) &
        (df["Inlier Ratio"] >= minimum_ratio)
    ]

    print(
        f"Inliers >= {minimum_inliers}, "
        f"ratio >= {minimum_ratio}: "
        f"{len(selected)} pairs"
    )

print("\nCOUNTRY-WISE STRICT CANDIDATES")

strict = df[
    (df["Geometric Inliers"] >= 100) &
    (df["Inlier Ratio"] >= 0.80)
]

print(strict.groupby("Country").size().to_string())

print("\nSPLIT COMBINATIONS")

print(
    df.groupby(["Split A", "Split B"]).size().to_string()
)
