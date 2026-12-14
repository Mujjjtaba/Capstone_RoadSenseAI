# Local inspection, review and maintenance workflow

RoadSense screens images and produces draft findings. Dashboard and History use the model’s recommendation until an inspector confirms a review. They then show the latest confirmed decision, including any priority override. A later draft keeps the previous confirmed decision in effect. Detection counts describe the model output, and the inspection report shows the model recommendation alongside the confirmed priority.

## Start the application

Use two PowerShell terminals from the project root:

```powershell
& 'C:\venvs\roadsense-ai\Scripts\Activate.ps1'
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

```powershell
cd frontend
npm run dev
```

Open http://localhost:5173. Restart the backend after upgrading. Startup creates missing review tables and restores the latest confirmed priority for existing inspections from their saved review history. Back up `database/roadsense.db` and `storage/` before a production upgrade. Use `DATABASE_URL` and `ROADSENSE_STORAGE_ROOT` for an isolated installation or test environment. This application is designed for local research use.

## Inspect and correct

1. Upload an original road photo in Inspect road. Low-resolution images are flagged. No detections means no prediction passed the threshold, not a damage-free road.
2. Optionally inspect weak candidates at 0.05 confidence. This explicitly reruns inference at the lower threshold and may show false alarms. It does not improve the checkpoint or establish severity.
3. Save the inspection report. In its Inspector review workspace, draw missing boxes, edit classes or coordinates, and delete false detections. Coordinates refer to original-image pixels. The coordinate editor also supports keyboard use.
4. Enter your inspector name and confirm that you checked the whole image for all four target classes. An empty confirmed annotation list is a reviewed negative image. Draft reviews are allowed but cannot enter a dataset.
5. Save. Every save records a new revision. Conflicting edits from an older browser revision receive HTTP 409 and require reloading. Review history records the named reviewer, annotations, grouping and repair context. Names are self-entered, not authenticated identities.

The original annotated image, raw model confidences, model version and detection rows remain unchanged. The review overlay displays the human corrections. A later model comparison can therefore distinguish misses, rejected detections and corrected classes. Changing annotations clears the confirmation checkbox in the UI.

## Demonstrate a missed pothole

1. In Inspect Road, upload [Czech_Czech_002501.jpg](../dataset/roadsense_yolo_grouped/images/val/Czech_Czech_002501.jpg) from the grouped validation split. Use the grouped YOLOv8n checkpoint, confidence 0.25, IoU 0.45 and local road importance. The CPU run returned zero detections.
2. Save the inspection. Open **Add box with coordinates**, choose D40, and enter the labeled pothole’s original pixel coordinates: x1 = 39, y1 = 407, x2 = 87, y2 = 428. The photo is 600 × 600 pixels. Check the full image, enter your inspector name and confirm the review. Keep dataset allocation on **exclude** because this image already belongs to the validation split.
3. Save the review. The confirmed priority is **Medium**, with a rule-based score of **3.07**. Open History and filter by Medium to find the record. The report retains the original zero detections and the initial **None Detected** recommendation.

## Location, repeat observations and repairs

Selecting another photo clears the coordinates, road name and notes. Running detection again on the same photo keeps manually edited coordinates. Saving records coordinates edited in the form as user-provided.

Enter real GPS coordinates or retain EXIF coordinates. Nearby observations within 50 metres appear as suggestions after saving coordinates. Compare their images and assign the same scene group only when they represent related views or repeated inspections of the same scene. GPS proximity alone never merges records. One scene can contain multiple physical defects.

Review & maintenance groups observations by this identifier and shows assignments, repair status, target dates and review state. Each observation keeps its own repair record and history; grouping does not propagate repair status to other observations. Video uses same-class IoU matching between adjacent sampled frames to show candidate tracks. These associations can break with camera motion and do not establish unique physical-defect counts. Video frames are still exploratory outputs; save individual road photos for durable review and repair records.

Set the responsible person/team, target date, notes and repair status. Upload an after-repair photo before marking repaired or verified; verification also requires inspector confirmation. Both before and after evidence remain accessible in the report. The application records inspector assertions; it does not infer repair completion from the after photo.

Priority factors expose category weights, defect counts, image-box coverage and road-importance multiplier. They are rule-based recommendations, not validated structural severity or physical size/depth. An inspector may override the label with a recorded explanation. Recalculation occurs when the review is saved. Validate these rules against independent engineer decisions before operational use.

## Build a local dataset

Collect representative local road photos, including wet/muddy scenes, water-filled potholes, cracks, intact pavement, ordinary puddles, shadows, different lighting and camera views. Add condition tags to each review. Record all visible defects in all four classes; missing crack labels create incorrect background supervision.

Use scene groups to keep related photos together. Assign whole groups to train, val or test. Decide the split before tuning. Most images can be used for training, but validation/test must independently cover relevant conditions, positives and negatives. Dataset allocation defaults to exclude. The app rejects known group/byte-identical overlap across included splits. It cannot identify every recompressed, cropped or adjacent-frame duplicate; inspect these manually. Editing a review changes future exports: retain a frozen export and manifest hash for each experiment.

Export reviewed dataset (YOLO) from Review & maintenance. The ZIP contains original images, four-class YOLO labels, confirmed empty negative labels, a manifest with hashes/review revisions, and a starter data.yaml. Identical content is deduplicated; conflicting labels stop export. The export is capped at 200 MB of source images; larger collections need a future batched export implementation. Export only images you have permission to use.

Extract into a new dataset directory, for example `dataset/local_reviewed_v1`. Keep `manifest.json` and labels together. The evaluator checks the image hashes, label contents, review status and scene-group split membership. Set data.yaml's path to the absolute extracted directory if using it directly with Ultralytics. The commands below construct their own absolute training manifests.

## Measure the baseline before training

From the activated environment at the project root:

```powershell
python -m ml.evaluate_local --dataset dataset/local_reviewed_v1 --weights runs/grouped_split/weights/best.pt --split val --output runs/local_evaluations/baseline_val.json
```

This evaluates confidence 0.05, 0.10, 0.25 and 0.40 with same-class one-to-one IoU matching at 0.5. Reports include TP/FP/FN, precision, recall and F1 for each class and condition, predictions and model/dataset hashes. A metric with no denominator is null, not a perfect result. Conditions can overlap; do not sum their counts. Latency includes preprocessing/drawing and first-call warmup, so it is not a controlled throughput benchmark.

Reports saved under `runs/local_evaluations/*.json` appear in Model & research → Local-road validation. Compare the same split/manifest across checkpoints. These fixed-threshold metrics are separate from the original RDD research mAP values.

## Fine-tune and compare

New photos and confirmed annotations are necessary. No new checkpoint is trained automatically from arbitrary uploads or the original test set.

```powershell
python -m ml.train_reviewed --dataset dataset/local_reviewed_v1 --name local_adaptation_v1 --epochs 30 --batch 8 --workers 2
```

This fine-tunes the existing grouped YOLOv8n checkpoint using original grouped RDD training images plus reviewed local TRAIN images. Original grouped validation selects the best checkpoint, helping retain four-class performance. Local val and test images are excluded from training; assess local validation separately. Exact local copies of any RDD image are rejected. The tool checks scene/label provenance, redirects caches, preserves original files, records environment/checkpoint/manifest hashes, and refuses an existing run directory. The preservation adapter requires installed Ultralytics 8.4.220. Use `--workers 0` for Windows worker issues; use a distinct name for every retry. Do not compare local test results repeatedly while choosing settings.

To start from a different already-downloaded four-class checkpoint, pass `--weights <checkpoint>`. For a larger COCO-pretrained YOLOv8s and supplemental public datasets, use the separate workflow in [POTHOLE_ADAPTATION.md](POTHOLE_ADAPTATION.md); COCO weights have different class names and are intentionally rejected by the reviewed fine-tuner. Both workflows require real evaluation before deployment.

```powershell
python -m ml.evaluate_local --dataset dataset/local_reviewed_v1 --weights runs/local_adaptation_v1/weights/best.pt --split val --output runs/local_evaluations/adapted_val.json
```

Choose a confidence threshold using validation results. Check crack performance as well as pothole recall, false alarms on intact/puddle scenes, and review time. When settings are fixed, evaluate each checkpoint on reserved local test data with one threshold:

```powershell
python -m ml.evaluate_local --dataset dataset/local_reviewed_v1 --weights runs/grouped_split/weights/best.pt --split test --thresholds 0.25 --output runs/local_evaluations/baseline_test.json
python -m ml.evaluate_local --dataset dataset/local_reviewed_v1 --weights runs/local_adaptation_v1/weights/best.pt --split test --thresholds 0.25 --output runs/local_evaluations/adapted_test.json
```

Also evaluate the adapted checkpoint on original grouped RDD validation, then the reserved test split after selection, using a new output directory:

```powershell
python -m ml.evaluate_preserved --weights runs/local_adaptation_v1/weights/best.pt --split val --output runs/local_adaptation_v1/rdd_val
python -m ml.evaluate_preserved --weights runs/local_adaptation_v1/weights/best.pt --split test --output runs/local_adaptation_v1/rdd_test
```

Local improvement alone does not demonstrate retained RDD performance. The app never promotes a checkpoint automatically.

## Select a validated checkpoint

Stop the backend and restart it in the activated environment:

```powershell
$env:ROADSENSE_WEIGHTS = (Resolve-Path 'runs/local_adaptation_v1/weights/best.pt').Path
$env:ROADSENSE_MODEL_VERSION = 'local-adaptation-v1'
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Check `/api/model/info` to confirm the version. Set the selected confidence in Settings. Existing inspection versions and research experiment results remain unchanged.

## Validation

```powershell
python -m unittest discover -s tests -v
cd frontend
npm run build
```

Workflow and API integration tests use temporary databases and storage. Model/dataset checks still require the existing trained weights and RDD data. The isolated workflow tests verify annotations, history/conflicts, evidence, grouping, split protection, negative export and fixed-threshold matching; they do not demonstrate improved model accuracy.
