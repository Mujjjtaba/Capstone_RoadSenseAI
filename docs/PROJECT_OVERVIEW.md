# Project Overview — RoadSense AI

**Full Title:** Cross-Geographical Road Damage Detection and Intelligent Maintenance Prioritisation

## 1. Problem Statement
Traditional road surface inspection relies on manual visual surveys, which are slow, labour-intensive, and difficult to scale consistently across large road networks. RoadSense AI automates the visual road-damage identification step by detecting and localising visible defects in road photographs (and sampled inspection video frames) using a YOLO object detector, while providing structured inspection reporting and transparent rule-based maintenance prioritisation.

## 2. Research Objectives
RoadSense AI is built as both a working full-stack software application and a reproducible machine learning research project addressing three questions:

1. **Objective A — Multi-Class Road Damage Detection:** Can a lightweight YOLO detector (`YOLOv8n`) identify four road-damage categories (`D00`, `D10`, `D20`, `D40`) across diverse geographical regions and camera perspectives?
2. **Objective B — Similarity-Aware Evaluation:** Does conventional country-stratified random splitting produce an overly optimistic evaluation when visually related road images cross train/validation/test boundaries, compared to a similarity-group-aware split?
3. **Objective C — Cross-Geographical Generalisation:** How well does a detector trained on six geographical subsets generalise to an unseen held-out country?

## 3. Supported Damage Categories (4-Class Controlled Setup)

| Class ID | Code | Damage Type |
|---:|---|---|
| 0 | `D00` | Longitudinal crack |
| 1 | `D10` | Transverse crack |
| 2 | `D20` | Alligator crack |
| 3 | `D40` | Pothole |

## 4. Key Scope & Responsibility Boundaries
- The RDD2022 dataset supports **4-class object detection** only.
- It does **not** contain ground-truth severity, repair urgency, GPS coordinates, or traffic load labels.
- Therefore, RoadSense AI's maintenance priority label (`Low`, `Medium`, `High`, `Urgent review`) is implemented as a **transparent rule-based decision-support score**, not an engineering-validated safety prediction.
