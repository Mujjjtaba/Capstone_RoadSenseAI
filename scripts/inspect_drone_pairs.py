from pathlib import Path
from PIL import Image

root = Path("dataset/roadsense_yolo/images")

pairs = [
    ("000057", "001773"),
    ("002132", "000062"),
    ("000558", "000645"),
    ("000175", "000006")
]

for a, b in pairs:

    print("\nPAIR:", a, "vs", b)

    for number in [a, b]:

        name = f"China_Drone_China_Drone_{number}.jpg"

        for split in ["train", "val", "test"]:

            path = root / split / name

            if path.exists():

                with Image.open(path) as im:

                    print(
                        split,
                        path.name,
                        "dimensions:", im.size,
                        "bytes:", path.stat().st_size
                    )
