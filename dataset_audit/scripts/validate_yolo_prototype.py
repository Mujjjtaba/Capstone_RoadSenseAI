from pathlib import Path

folder = Path(
    "dataset_audit/reports/yolo_conversion_prototype"
)

label_files = list(folder.glob("*.txt"))

total_boxes = 0
errors = []

for file in label_files:
    for line_number, line in enumerate(
        file.read_text(encoding="utf-8").splitlines(), start=1
    ):
        values = line.split()

        if len(values) != 5:
            errors.append(f"{file.name}: incorrect number of values")
            continue

        class_id = int(values[0])
        coordinates = [float(value) for value in values[1:]]

        if class_id not in [0, 1, 2, 3]:
            errors.append(f"{file.name}: invalid class ID")

        if not all(0 <= value <= 1 for value in coordinates):
            errors.append(f"{file.name}: coordinate outside 0-1")

        if coordinates[2] <= 0 or coordinates[3] <= 0:
            errors.append(f"{file.name}: invalid box dimensions")

        total_boxes += 1

print("\nYOLO VALIDATION")
print("Label files:", len(label_files))
print("Bounding boxes:", total_boxes)
print("Errors:", len(errors))

for error in errors:
    print(error)

if not errors:
    print("SUCCESS: All prototype annotations passed validation.")
