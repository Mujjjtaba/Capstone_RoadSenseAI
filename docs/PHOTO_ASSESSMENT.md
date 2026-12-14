# Road photo assessment

The image inspection page answers “Does this road visibly need attention?” using three local models. The original four-class RDD detector still provides crack and pothole boxes. A supervised classifier looks for broader surface deterioration and waterlogging across five views of the photo. A supplemental detector localizes water-filled potholes. Saved reports retain the original findings and conditional repair guidance.

## Training data

| Source | Use |
| --- | --- |
| Internet road photos | The publisher supplies 352 normal-road photos and 329 pothole photos. The prepared scene split retained 679 images. [Dataset](https://www.kaggle.com/datasets/atulyakumar98/pothole-detection-dataset) |
| Road Traversing Knowledge, Brazil | We used the pixel masks on 701 scenes. A crack, pothole or puddle pixel marks a positive scene. Repaired patches alone do not. [Rateke, von Wangenheim and Toledo](https://data.mendeley.com/datasets/hssswvmjwf/1) |
| Bangladesh multi-class road surfaces | The released COCO archive contains 3,154 original scenes and 6,304 annotations. We used its actual bounding boxes and grouped the originals. The publication also describes derived crops. [Moni and colleagues](https://data.mendeley.com/datasets/c43y93xswd/1) |
| Kent wet and dry potholes | Independent evaluation only. The archive labels wet and dry holes under the same pothole class. The evaluation uses 120 seeded, perceptually screened positives. [Dib, Sirlantzis and Howells](https://data.mendeley.com/datasets/tp95cdvgm8/1) |

The scene classifier uses a frozen CLIP ViT-B/32 encoder, the whole frame, and four overlapping crops. A regularized logistic classifier learns from the full-frame and pooled crop embeddings. The group split yielded 686 training, 357 calibration and 337 test photos. Perceptual hashes and high image-embedding similarity group apparent duplicates. RTK images in contiguous blocks of 20 stay together. The training run screened local uploads by perceptual hash. These checks can miss cropped duplicates or repeated locations. [CLIP model and preprocessing](https://github.com/openai/CLIP)

The supplemental YOLOv8n detector started from the RDD checkpoint. It trained for 18 epochs at 448 pixels on 2,252 images, including intact-road controls, with 888 calibration and 891 test images. We grouped known capture sequences, filename copies and perceptual matches. Each class needed at least eight correctly localized calibration boxes, at least 75% box precision at IoU 0.5, and false alarms on at most 2.5% of calibration controls. Water-filled potholes met the criteria at a model score of 0.40. The other four supplemental classes did not qualify. A further trial requiring two overlapping crops to agree also failed calibration and is excluded from the website.

## Measured performance

The comparison used the same images for the previous and updated upload pipelines at the default RDD threshold of 0.25. Counts below use the affirmative attention result. A possible result requests review and is excluded from affirmative counts.

| Photo set | Labeled positive / negative | Previous positives found | Updated positives found | Previous / updated false alarms |
| --- | ---: | ---: | ---: | ---: |
| Internet road photos | 66 / 71 | 37 | 65 | 5 / 3 |
| RTK low-resolution road scenes | 10 / 190 | 6 | 6 | 60 / 56 |
| Independent Kent pothole subset | 120 / 0 | 91 | 119 | Cannot estimate |

On the Bangladesh detector test split the water detector localized 93 of 240 labeled water-filled holes, with 19 false boxes. That yields 83.0% precision and 38.8% recall. The detector gave no affirmative water boxes on the 261 supplemental negative images in that split. These are region-level results. The 119/120 Kent figure measures whether an image warranted attention and does not measure localization or water recognition.

The RTK test contained few positive examples and many false alarms. The internet and RTK holdouts were also examined while developing the evidence rules. The independently sourced Kent set contains positives only. These results do not establish accuracy on arbitrary uploads, aerial roads or pavement types. The live smoke test also included a wet, apparently intact lane and an apparently intact RDD highway. Neither triggered a damage alert. [Wet lane photographed by DS Pugh, CC BY-SA 2.0](https://commons.wikimedia.org/wiki/File:Wet_road_in_the_rain_-_geograph.org.uk_-_4592267.jpg)

## How to interpret an upload

- A water-filled pothole box indicates where to inspect. A single physical hole can span multiple boxes. Check depth, drainage, base condition and pavement material before choosing a patch.
- A strong whole-photo flag identifies a road worth inspecting and can stand alone without a box. An intermediate flag asks for review. The classifier checks visual similarity to intact, wet, gravel and unrelated scenes alongside the learned decision.
- When a modest RDD box conflicts with a strongly quiet whole-photo reading, the result asks for visual review and retains the box. When all evidence is insufficient, the application leaves the road unassessed.
- The maintenance score uses the established RDD evidence. An unscored scene or surface finding receives **Pending field review**. A confirmed inspector decision supersedes the model priority.

## Running and reproducing

Use the existing Python 3.11 environment and RDD weights. Install the runtime requirements and run `python -m scripts.install_scene_weights` once. The installer verifies the official CLIP checkpoint by SHA-256. The fitted head is in `config/road_scene_head.json` and the calibrated surface checkpoint is in `models/road_surface_v1.pt`. Image inference runs locally. The health endpoint publishes the availability of both additional models.

To reproduce training in a fresh workspace, place the published archives in `dataset/` under the names `pothole-scenes.zip`, `RTK.zip` and `bd-road-surface.zip`. Supply `kent-potholes.zip` for the independent evaluation. Keep any regression photos to exclude in a separate local folder. The exact membership of a new split depends on which exclusions are supplied.

```powershell
python -m scripts.train_road_scene --exclude-dir storage/originals
python -m scripts.prepare_surface_detector
python -m scripts.train_surface_detector
python -m scripts.calibrate_surface_detector
```

Candidate artifacts are written under `runs/road_scene` and `runs/surface_v1`. To evaluate another candidate in an isolated checkout, copy its head to `config/road_scene_head.json`, its calibration policy to `config/surface_detector.json`, and its matching best checkpoint to `models/road_surface_v1.pt`. Run `python -m scripts.evaluate_scene_triage` there for the paired results. The output contains counts for both affirmative alerts and all review flags.
