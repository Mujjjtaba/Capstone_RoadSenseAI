# Model Training — RoadSense AI

## 1. Transfer Learning Setup
All three experiments were trained using **transfer learning** from COCO-pretrained `yolov8n.pt` (`models/pretrained/yolov8n.pt`, 6.2 MB), fine-tuning the detection head from 80 COCO classes to our 4 road-damage classes (`D00`, `D10`, `D20`, `D40`).

The website's grouped YOLOv8n (Nano) checkpoint contains 3,138,732 parameters. Its saved file is 6,506,666 bytes (6.51 MB or 6.21 MiB). The default inference image size is 640 pixels.

## 2. Hardware & Environment
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (6.00 GB VRAM)
- **Software:** Python 3.11.5, PyTorch 2.11.0+cu128, CUDA 12.8, Ultralytics 8.4.220
- **Peak Training VRAM:** ~2.47–2.52 GB at `batch=16`, `imgsz=640`, `amp=True`

## 3. Training Runs Summary

| Experiment | Dataset | Train / Val Images | Epochs | Duration | Best Checkpoint |
|---|---|---|---:|---:|---|
| `random_split` | `roadsense_yolo` | 24,752 / 3,091 | 30 | 8,880.48 s (~2h 28m) | `runs/random_split/weights/best.pt` |
| `grouped_split` | `roadsense_yolo_grouped` | 24,888 / 3,024 | 30 | 12,398.76 s (~3h 27m) | `runs/grouped_split/weights/best.pt` |
| `held_out_japan` | 5 training countries across 6 capture subsets | 20,939 / 2,534 | 20 | 7,477.18 s (~2h 05m) | `runs/held_out_japan/weights/best.pt` |

## 4. Reproducing Training (Windows PowerShell)
```powershell
& "C:\venvs\roadsense-ai\Scripts\Activate.ps1"
python ml/train.py --experiment random_split
python ml/train.py --experiment grouped_split
python ml/train.py --experiment held_out_japan
```

## Grouped pothole pilot

Run these commands from the repository root with the grouped dataset and its baseline checkpoint available.

```powershell
python -m scripts.prepare_grouped_pilot
python -m ml.train --experiment grouped_pilot_v1
python -m ml.evaluate_grouped --weights runs/grouped_split/weights/best.pt --output runs/baseline_val.json
python -m ml.evaluate_grouped --weights runs/grouped_pilot_v1/weights/best.pt --output runs/pilot_val.json
```

The pilot starts from the grouped checkpoint. It draws up to 110 pothole scenes, 160 other damage scenes and 60 empty scenes per capture subset from the final grouped training manifest. The resulting 2,012 images contain 648 pothole scenes. All 3,024 grouped validation images stay in validation. Selection uses seed 42 and the preparation summary records the source manifest hash. This experiment includes Japanese training scenes and is eligible for grouped evaluation only.

The four-epoch run uses 640-pixel inputs, batch 8, AdamW at 0.0002, full precision and no mosaic. The baseline and pilot comparison measures the combined effect of fine-tuning and sampling. For a training-resolution comparison, run both commands below with the original COCO initialization and the complete grouped training set.

```powershell
python -m ml.train --experiment grouped_split --imgsz 640 --batch 8 --epochs 60 --name grouped_60_640
python -m ml.train --experiment grouped_split --imgsz 960 --batch 8 --epochs 60 --name grouped_60_960
```

The grouped evaluator reports per-class AP50, one-to-one matches and false detections at confidence 0.25 and NMS IoU 0.45. It uses a prediction floor of 0.001 to calculate AP. Grouped batches contain matching image shapes. Keep the batch size fixed across comparisons. Use `--batch 1` for single-image inference. Pothole size bands always refer to a 640-pixel input so their membership stays comparable across resolutions. On validation the report also finds a pothole threshold within the chosen false-detection budget. For test, pass a previously chosen threshold with `--confidence`.

Add `--errors runs/pothole_errors.csv` to export each missed pothole and false detection at the selected threshold. Each row includes the image name, country and box in original pixels. A missed annotation's neighbor is the overlapping prediction with the largest IoU, including low-confidence and other-class detections. A false detection's neighbor is the overlapping ground-truth annotation with the largest IoU. Blank neighbor fields indicate zero overlap. Use these rows to distinguish a low-scoring pothole, a poorly localized box and a prediction on unrelated pavement during visual review.

The `grouped_continuation_v1` experiment fine-tunes the grouped checkpoint for three epochs on all 24,888 training scenes at learning rate 0.0001. Run it with `python -m ml.train --experiment grouped_continuation_v1`. To reproduce the inference-only comparisons on the baseline, add `--imgsz 960` or `--augment` separately to the grouped evaluation command and choose a new output filename for each.

If a run stops after a completed epoch, repeat its original experiment and run name with `--resume`. The trainer loads the optimizer and epoch from `weights/last.pt`, checks the CSV history against the checkpoint, and reuses the saved configuration. A process lock allows one trainer per output directory.
