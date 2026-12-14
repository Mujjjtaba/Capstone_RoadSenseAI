import xml.etree.ElementTree as ET
from pathlib import Path

root = Path(r"C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022\RDD2022\United_States\United_States\train\annotations\xmls")

names = [
    "United_States_001623.xml",
    "United_States_003917.xml"
]

for name in names:

    path = root / name
    tree = ET.parse(path)
    annotation = tree.getroot()

    print("\n", name)

    for i, obj in enumerate(annotation.findall("object"), 1):

        box = obj.find("bndbox")

        print(
            i,
            obj.findtext("name"),
            [
                box.findtext("xmin"),
                box.findtext("ymin"),
                box.findtext("xmax"),
                box.findtext("ymax")
            ]
        )
