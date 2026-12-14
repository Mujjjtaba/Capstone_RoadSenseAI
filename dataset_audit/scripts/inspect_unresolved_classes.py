from pathlib import Path
from lxml import etree
from PIL import Image, ImageDraw
import math

DATASET_ROOT = Path(
    r"C:\Users\kamal\OneDrive\Desktop\RDD2022_released_through_CRDDC2022\RDD2022"
)

OUTPUT = Path(
    "dataset_audit/reports/unresolved_class_samples.jpg"
)

TARGETS = {"Block crack", "D0w0", "Repair"}

samples = []

for country_dir in sorted(DATASET_ROOT.iterdir()):
    if not country_dir.is_dir():
        continue

    for xml_dir in country_dir.rglob("xmls"):
        image_dir = xml_dir.parent.parent / "images"

        for xml_file in xml_dir.glob("*.xml"):
            root = etree.parse(str(xml_file)).getroot()

            labels = [
                obj.findtext("name", default="").strip()
                for obj in root.findall("object")
            ]

            matching = TARGETS.intersection(labels)

            if not matching:
                continue

            image_path = image_dir / (xml_file.stem + ".jpg")

            if image_path.exists():
                samples.append((country_dir.name, image_path, xml_file, matching))

            if sum(1 for s in samples if s[3] & {"Block crack"}) >= 6 and \
               sum(1 for s in samples if s[3] & {"D0w0"}) >= 6 and \
               sum(1 for s in samples if s[3] & {"Repair"}) >= 6:
                break

        if sum(1 for s in samples if s[3] & {"Block crack"}) >= 6 and \
           sum(1 for s in samples if s[3] & {"D0w0"}) >= 6 and \
           sum(1 for s in samples if s[3] & {"Repair"}) >= 6:
            break

selected = []

for label in TARGETS:
    matches = [s for s in samples if label in s[3]]
    selected.extend(matches[:6])

if not selected:
    raise RuntimeError("No matching images found. Check dataset paths.")

columns = 3
cell_w, cell_h = 420, 340
rows = math.ceil(len(selected) / columns)

sheet = Image.new(
    "RGB",
    (columns * cell_w, rows * cell_h),
    "white"
)

draw = ImageDraw.Draw(sheet)

for index, (country, image_path, xml_file, matching) in enumerate(selected):
    image = Image.open(image_path).convert("RGB")
    root = etree.parse(str(xml_file)).getroot()

    scale = min((cell_w - 20) / image.width, (cell_h - 65) / image.height)
    image = image.resize(
        (int(image.width * scale), int(image.height * scale))
    )

    x = (index % columns) * cell_w
    y = (index // columns) * cell_h

    sheet.paste(image, (x + 10, y + 35))

    draw.text(
        (x + 10, y + 8),
        f"{country} | {xml_file.stem} | {', '.join(sorted(matching))}",
        fill="black"
    )

    for obj in root.findall("object"):
        name = obj.findtext("name", default="").strip()
        if name not in TARGETS:
            continue

        box = obj.find("bndbox")
        xmin = int(float(box.findtext("xmin")))
        ymin = int(float(box.findtext("ymin")))
        xmax = int(float(box.findtext("xmax")))
        ymax = int(float(box.findtext("ymax")))

        left = x + 10 + int(xmin * scale)
        top = y + 35 + int(ymin * scale)
        right = x + 10 + int(xmax * scale)
        bottom = y + 35 + int(ymax * scale)

        draw.rectangle((left, top, right, bottom), outline="red", width=3)
        draw.text((left, max(y + 35, top - 15)), name, fill="red")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
sheet.save(OUTPUT, quality=95)

print("Samples selected:", len(selected))
print("Image saved at:", OUTPUT.resolve())
