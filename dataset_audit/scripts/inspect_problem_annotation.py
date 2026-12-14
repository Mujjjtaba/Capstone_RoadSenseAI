
from pathlib import Path
from lxml import etree
from PIL import Image, ImageDraw

image_path = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022\RDD2022\Japan\Japan\train\images\Japan_001265.jpg"
)

xml_path = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022\RDD2022\Japan\Japan\train\annotations\xmls\Japan_001265.xml"
)

output_path = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RoadSenseAI\dataset_audit\reports\Japan_001265_overlay.jpg"
)

image = Image.open(image_path).convert("RGB")
draw = ImageDraw.Draw(image)

tree = etree.parse(str(xml_path))
root = tree.getroot()

for index, obj in enumerate(root.findall("object"), start=1):

    class_name = obj.findtext("name")
    box = obj.find("bndbox")

    xmin = float(box.findtext("xmin"))
    ymin = float(box.findtext("ymin"))
    xmax = float(box.findtext("xmax"))
    ymax = float(box.findtext("ymax"))

    if xmax <= xmin or ymax <= ymin:

        x = int(xmin)
        y = int(ymin)

        draw.line(
            (x - 10, y, x + 10, y),
            fill="red",
            width=3
        )

        draw.line(
            (x, y - 10, x, y + 10),
            fill="red",
            width=3
        )

        draw.text(
            (x + 10, y - 20),
            f"INVALID {class_name}",
            fill="red"
        )

    else:

        draw.rectangle(
            (xmin, ymin, xmax, ymax),
            outline="lime",
            width=3
        )

        draw.text(
            (xmin, max(0, ymin - 15)),
            f"{index}: {class_name}",
            fill="lime"
        )

image.save(output_path)

print("Overlay created successfully:")
print(output_path)
