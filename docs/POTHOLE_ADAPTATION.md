# RoadSense AI pothole adaptation

This application experiment combines grouped RDD2022 training images with supplemental potholes and trains a COCO-pretrained YOLOv8s. It preserves the original random, grouped, and held-out-Japan experiments. A larger model and supplemental data may improve pothole recall, but improvement on wet or muddy roads must be measured.

## Project structure review

| Location | Role and assessment |
| --- | --- |
| `backend/` | FastAPI routes, SQLAlchemy models, schemas, storage, and EXIF handling. Inference is appropriately delegated to `ml/`. |
| `frontend/src/` | React pages, shared layout, API client, settings. Research results and inspection records already have separate views. |
| `ml/` | Training, evaluation, inference, held-out-country manifests, and rule-based prioritisation. Keep application adaptation separate from the controlled experiment configuration. |
| `scripts/`, `dataset_audit/` | Substantial conversion, duplicate, similarity, and split auditing work. Reuse that methodology when reviewing supplemental images. |
| `config/` | Research experiment settings, dataset YAMLs, split manifests, and Ultralytics settings. Existing absolute YAML paths are machine-specific. |
| `dataset/`, `runs/` | Research inputs and artifacts. Preserve these as experiment records; adaptation only adds new subdirectories. |
| `tests/`, `docs/` | Existing inference, dataset, and API checks plus methodology documentation. The old `EXISTING_PROJECT_ASSESSMENT.md` is a historical snapshot: it still describes training as not started. |

The root `requirements.txt` omits major runtime dependencies including torch, ultralytics, FastAPI, SQLAlchemy, uvicorn and python-multipart. Use the working environment for these commands; capture its packages rather than reinstalling from that incomplete file. Existing API integration tests use the configured database and storage, so isolate them before using them in CI.

The backend already supports `ROADSENSE_WEIGHTS` and `ROADSENSE_MODEL_VERSION`. The accompanying changes make an explicit missing checkpoint fail instead of silently reverting to a research model, validate the four class names, and derive the architecture display from the checkpoint rather than hardcoding YOLOv8n. Research metrics remain restricted to the original three runs.

## Activate and verify the working environment

Run all commands from the project root in PowerShell. The default `python` on this machine points to Python 3.13, so activate the existing environment first.

```powershell
Set-Location 'C:\Users\kamal\OneDrive\Desktop\RoadSenseAI'
& 'C:\venvs\roadsense-ai\Scripts\Activate.ps1'
python -c "import sys,torch,ultralytics; print(sys.version); print(torch.__version__, torch.version.cuda); print(ultralytics.__version__); print(torch.cuda.is_available())"
```

The preservation adapter is intentionally pinned to the installed Ultralytics `8.4.220` internals. It stops on a different version. Do not upgrade packages during this experiment. Training records the actual Python, torch, CUDA, Ultralytics, GPU, and installed packages.

## Download and prepare supplemental data

The [IVCNZ dataset authors](https://github.com/jaygala24/pothole-detection) describe 1,243 web-collected pothole images with paired YOLO text labels. The source does not establish how many show wet or water-filled potholes. Review those conditions visually; do not describe this dataset as verified wet-road coverage. The repository provides an MIT license; web-sourced image rights still deserve review before redistributing images in a deployed product.

```powershell
python scripts/prepare_pothole_adaptation.py download
Get-FileHash 'dataset/pothole_supplemental/Pothole.Dataset.IVCNZ.zip' -Algorithm SHA256
```

For explicit wet-road coverage, also download `Potholes.zip` from [An Annotated Water-Filled and Dry Potholes Dataset](https://data.mendeley.com/datasets/tp95cdvgm8/1), version 1, into `dataset/pothole_supplemental/water_filled.zip`. The official repository supplies separate `IMG`, `XML`, and YOLO `TXT` directories under CC BY 4.0. The [authors' paper](https://repository.essex.ac.uk/37511/1/1-s2.0-S2352340923003256-main.pdf) describes 713 phone images, including reflective and muddy water-filled potholes. This is a closer training-domain match for your example, though it does not guarantee recognition of unpaved puddles. Use the repository's file download control; a stable direct ZIP asset URL was not verified.

Extract the downloaded archive, locate the two folders, and prepare both sources together:

```powershell
Get-FileHash 'dataset/pothole_supplemental/water_filled.zip' -Algorithm SHA256
Expand-Archive -LiteralPath 'dataset/pothole_supplemental/water_filled.zip' -DestinationPath 'dataset/pothole_supplemental/water_filled_raw'
$wetImages = @(Get-ChildItem 'dataset/pothole_supplemental/water_filled_raw' -Directory -Recurse | Where-Object Name -eq 'IMG')
$wetLabels = @(Get-ChildItem 'dataset/pothole_supplemental/water_filled_raw' -Directory -Recurse | Where-Object Name -eq 'TXT')
if ($wetImages.Count -ne 1 -or $wetLabels.Count -ne 1) { throw 'Locate exactly one IMG and TXT directory before continuing.' }
python scripts/prepare_pothole_adaptation.py prepare --archive 'dataset/pothole_supplemental/Pothole.Dataset.IVCNZ.zip' --wet-images $wetImages[0].FullName --wet-labels $wetLabels[0].FullName --source-class 0 --supp-repeat 2 --rdd-d40-repeat 1
```

Retain the water-filled ZIP and its hash with the experiment inputs. The script expects image and label relative stems to match in IMG/TXT; it stops on missing labels. If you are initially testing IVCNZ alone, omit the wet flags:

```powershell
python scripts/prepare_pothole_adaptation.py prepare --archive 'dataset/pothole_supplemental/Pothole.Dataset.IVCNZ.zip' --source-class 0 --supp-repeat 2 --rdd-d40-repeat 1
```

The downloader uses normal HTTPS verification, validates ZIP CRCs, and records its source URL and SHA-256. The checksum records exactly which archive was used; it is not an independently published authenticity checksum. If a valid archive already exists, skip download and pass it to `prepare`. Existing files and prepared outputs are never replaced.

If the ZIP is already extracted into your existing `raw` directory:

```powershell
python scripts/prepare_pothole_adaptation.py prepare --raw 'dataset/pothole_supplemental/raw' --source-class 0 --supp-repeat 2
```

Use one preparation command. The raw option expects the IVCNZ paired layout (`img-1.jpg`, `img-1.txt`), not a generic Roboflow directory; the wet flags may also accompany `--raw`. Labels must contain only the specified source class and five valid YOLO fields. Unknown classes, missing labels, non-finite values, and invalid boxes stop preparation instead of silently becoming background. Empty labels require manual review.

Preparation reads and hashes all grouped RDD images, excludes byte-identical supplemental copies of any RDD split, deduplicates supplemental images, and creates a deterministic 80/10/10 supplemental split using seed 42. It rejects conflicting labels for identical supplemental images. It writes new labels with class `3` and unchanged coordinates. Original supplemental labels and both research datasets remain untouched.

New output:

```text
dataset/pothole_supplemental/
  Pothole.Dataset.IVCNZ.zip
  Pothole.Dataset.IVCNZ.source.json
  raw_ivcnz/                        # source files, if using --archive
  prepared/images/{train,val,test}/ # supplemental images only
  prepared/labels/{train,val,test}/ # remapped class 3 labels
config/datasets/pothole_adapted/
  data.yaml                        # combined train; original RDD val/test
  supplemental.yaml                # same train; supplemental val/test
  train.txt
  rdd_val.txt
  rdd_test.txt
  supplemental_val.txt
  supplemental_test.txt
  summary.json                     # counts, hashes, sources, exclusions, assignments
```

The combined manifests contain absolute forward-slash image paths, including repeated training entries. They reference existing RDD files without copies or links. Supplemental training images appear twice by default; original RDD images appear once. Set `--rdd-d40-repeat 2` during initial preparation to repeat original D40-positive training images as well. An image containing cracks and potholes repeats all its annotations. Validation and test lists are never oversampled. Ultralytics documents [text-list oversampling](https://docs.ultralytics.com/guides/preprocessing-annotated-data/).

Before training, inspect `summary.json`, example remapped labels, and representative wet, dry, close-up, and muddy images. Byte hashing does not catch recompressed, cropped, or adjacent-frame duplicates. Apply perceptual/geometric review across supplemental splits and against RDD, keeping related scenes together. The generated supplemental split is provisional until that review. If revising membership, update the supplemental manifests and provenance before training and freeze them thereafter.

Pothole-only annotations are incomplete four-class supervision when cracks are also visible: YOLO treats those unlabelled cracks as background. Add complete four-class annotations to the prepared copies, or exclude such images from the manifests. This is particularly important before increasing supplemental oversampling. Additional wet-road examples must have defensible pothole labels; an ordinary puddle or a reflection alone does not establish a pothole. Keep puddles, shadows, wet intact pavement, and mud without potholes in an independently reviewed negative evaluation set.

## TLS failures

On your mobile connection, retry with the normal downloader above. Do not use `curl -k`, `verify=False`, or an unverified SSL context. If campus TLS interception still causes failures later, obtain the institution's verified CA certificate from campus IT. For Python's downloader, point `SSL_CERT_FILE` to an IT-provided PEM trust bundle containing the required chain and retry:

```powershell
$env:SSL_CERT_FILE = 'C:\certificates\campus-trust-bundle.pem'
python scripts/prepare_pothole_adaptation.py download
```

Windows `curl.exe` using Schannel uses the Windows certificate trust store; its campus root must be installed through your institution's normal process. A Python trust bundle does not configure Schannel. A failed `.zip.part` is retained for inspection; rename that incomplete file before retrying.

## Train YOLOv8s

```powershell
python ml/train_adapted.py train --epochs 60 --batch 8 --workers 2
```

This downloads `models/pretrained/yolov8s.pt` if needed and starts from COCO weights, not the YOLOv8n research checkpoint. The architecture cannot be changed from n to s by renaming a checkpoint. Settings include `imgsz=640`, `amp=True`, `cache=False`, CUDA device 0, AdamW, seed 42, deterministic mode, patience 15, and mosaic disabled for the last 10 epochs. AMP reduces memory demand; [Ultralytics training settings](https://docs.ultralytics.com/usage/cfg/) describe the arguments. Exact repeatability still depends on hardware and CUDA operations.

Start with batch 8 on 6 GB VRAM. Batch 16 may fit depending on available VRAM, but is not guaranteed. Stop other GPU workloads first. If an out-of-memory failure leaves an incomplete run, retain it and start a distinctly named run with batch 4:

```powershell
python ml/train_adapted.py train --name yolov8s_adapted_batch4 --epochs 60 --batch 4 --workers 2
```

Output defaults to exactly `runs/yolov8s_adapted/weights/best.pt`. Existing run directories cause an error. Use a new name for an ablation or retry. The Windows multiprocessing main guard is present; use `--workers 0` if worker startup causes problems.

The runner redirects label caches into the new output directory and refuses JPEG repair in place. `cache=False` alone disables image caching, not label-cache writes. Snapshots of manifests, dataset configuration, preparation provenance, and environment accompany each run. Do not run the old generic training/evaluation scripts for this preservation-sensitive workflow.

## Evaluate and interpret the results

During training, best-checkpoint selection uses the original grouped RDD validation set, preserving a four-class selection criterion. Check supplemental validation separately before opening either test set:

```powershell
python ml/train_adapted.py evaluate --name supplemental_val --data config/datasets/pothole_adapted/supplemental.yaml --split val --batch 8
```

After fixing data, hyperparameters, and confidence thresholds, evaluate once on each reserved test domain:

```powershell
python ml/train_adapted.py evaluate --name grouped_test --data config/datasets/pothole_adapted/data.yaml --split test --batch 8
python ml/train_adapted.py evaluate --name supplemental_test --data config/datasets/pothole_adapted/supplemental.yaml --split test --batch 8
```

Evaluation writes to `runs/yolov8s_adapted/evaluations/<name>/`, never the baseline runs. For a differently named training run, pass `--run yolov8s_adapted_batch4`. Each evaluation name must be new. Metrics include per-class precision, recall, AP50 and AP50-95. Supplemental metrics have only D40 ground truth; do not compare their mean AP directly with four-class RDD mean AP. Missing crack annotations also make supplemental crack false-positive accounting unreliable.

Compare original grouped test results against the adapted model on that same test set, including D40 recall/precision and all three crack APs. Build a separate, fully annotated wet/close-up target-domain validation/test set for the actual application claim; include negative scenes to measure false alarms. Measure deployment precision and recall at confidence 0.25 explicitly: the standard validation precision/recall fields use Ultralytics' curve-derived operating point and are not automatically the application's fixed threshold.

YOLOv8s costs more memory and inference latency. Oversampling can increase D40 recall while reducing precision or crack performance, and can overfit web-image backgrounds or watermarks. Increasing capacity does not resolve an absent visual signal beneath opaque water. Lower confidence may reveal weak candidates but can increase puddle/shadow detections. Zero detections means no prediction passed the threshold; it does not establish a damage-free road.

The adapted result changes architecture, data, and training budget simultaneously. It is an application result, not a controlled replacement for the random-versus-grouped comparison. To attribute improvements, run separate new-directory ablations with equal budgets (s on grouped only; s on combined data with repeats 1 and 2). Keep the published baseline numbers unchanged. This model trains on grouped Japan images and may encounter Japan in web sources, so it cannot inherit the original unseen-Japan claim.

## Select the checkpoint in FastAPI

After evaluation, stop the existing backend and start it from the activated environment:

```powershell
$env:ROADSENSE_WEIGHTS = (Resolve-Path 'runs/yolov8s_adapted/weights/best.pt').Path
$env:ROADSENSE_MODEL_VERSION = 'yolov8s-rdd2022-pothole-adapted-v1'
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

In another terminal, inspect `/api/health` and `/api/model/info`:

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/api/health'
Invoke-RestMethod 'http://127.0.0.1:8000/api/model/info'
```

Confirm `model_loaded`, the adapted version, and the s architecture. The detector is cached in process, so a full backend restart is required. Predictions and new inspection records carry the adapted version; old inspection versions remain unchanged. The `training_dataset` counts in model info are marked as a research reference, not combined-data counts. Adapted provenance and results are in the new run; `/api/experiments` continues to expose only the three research baselines.

To return to the default grouped checkpoint, stop the backend, remove the overrides, and restart:

```powershell
Remove-Item Env:ROADSENSE_WEIGHTS -ErrorAction SilentlyContinue
Remove-Item Env:ROADSENSE_MODEL_VERSION -ErrorAction SilentlyContinue
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

## Verify the workflow code

```powershell
python -m unittest discover -s tests -p test_pothole_adaptation.py -v
python -m unittest discover -s tests -p test_model_selection.py -v
```

These checks use temporary dataset fixtures and mocked model selection. They verify remapping, manifest weighting, exact duplicate exclusions, overwrite refusal, unchanged original files, actual Ultralytics cache redirection, and refusal to repair a corrupt JPEG in place. They do not establish accuracy or GPU memory fit.
