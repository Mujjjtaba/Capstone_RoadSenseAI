# Experimental Methodology — RoadSense AI

## 1. Research Questions
1. **Detection Capability (Objective A):** Can a compact YOLO detector (`YOLOv8n`) detect and classify 4 road-damage categories (`D00`, `D10`, `D20`, `D40`) across multi-country, multi-perspective road imagery?
2. **Leakage & Split Sensitivity (Objective B):** How do test metrics differ between a conventional country-stratified random split (`roadsense_yolo`) and a similarity-group-aware split (`roadsense_yolo_grouped`) under identical training hyperparameters?
3. **Cross-Geographical Generalisation (Objective C):** How well does a detector trained on five countries across six capture subsets transfer to Japan?

## 2. Controlled Hyperparameters
To ensure a fair comparison between Experiment 1 (`random_split`) and Experiment 2 (`grouped_split`), both runs use identical settings defined in `config/experiments.json`:
- **Base Weights:** `yolov8n.pt` (COCO-pretrained transfer learning, fine-tuned to 4 classes)
- **Resolution:** `imgsz = 640`
- **Batch Size:** `16` (verified ~2.0–2.5 GB peak VRAM on 6 GB RTX 4050)
- **Epochs:** `30` (with `patience = 10`, `close_mosaic = 10`)
- **Optimizer:** `AdamW` (`lr0 = 0.00125`, `momentum = 0.9`, `weight_decay = 0.0005`)
- **Precision:** Automatic Mixed Precision (`amp = true`)
- **Seed & Determinism:** `seed = 42`, `deterministic = true`

## 3. Evaluation Metrics
- **Precision:** $\frac{TP}{TP + FP}$ — fraction of predicted boxes that match a ground-truth box.
- **Recall:** $\frac{TP}{TP + FN}$ — fraction of ground-truth objects successfully detected.
- **F1 Score:** $\frac{2 \times P \times R}{P + R}$ — harmonic mean of precision and recall.
- **IoU (Intersection over Union):** $\frac{\text{Area of Intersection}}{\text{Area of Union}}$ — spatial overlap between predicted and ground-truth boxes.
- **mAP@50:** Mean Average Precision at $\text{IoU} = 0.50$.
- **mAP@50-95:** Mean Average Precision averaged over IoU thresholds $0.50, 0.55, \dots, 0.95$.

## 4. Cross-Geographical Validation Design
Using `ml/prepare_held_out_country.py`, `Japan` is held out completely:
- **Train / Val:** Drawn strictly from the other 6 subsets (`China_Drone`, `China_MotorBike`, `Czech`, `India`, `Norway`, `United_States`).
- **Test:** Evaluated strictly on `Japan` images (`4,926` images), with zero overlap verified programmatically.

The tracked dataset YAMLs and Japan image lists resolve relative to their locations in the checkout. Keep the prepared datasets under `dataset/` when relocating the repository. To produce a new geographic holdout, use the grouped manifest and the original COCO initialization. For example, `python -m ml.prepare_held_out_country --country China` puts both Chinese capture subsets in test.
