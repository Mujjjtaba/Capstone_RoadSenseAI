# Training data and published partitions

To try the website, use the [crack](examples/cracks.jpg), [pothole](examples/pothole.jpg) and [background](examples/background.jpg) photos on the Inspect page. The [crack annotation](examples/cracks.txt) records class, centre x, centre y, width and height as fractions of the image dimensions. These samples come from the reserved RDD test set. Keep their test assignments if you reuse them.

## RDD2022

The [original RDD2022 release](https://doi.org/10.6084/m9.figshare.21431547.v1) contains 47,420 images. Download the [publisher ZIP, 13.26 GB](https://ndownloader.figshare.com/files/38030910) for the original images and XML. The publisher lists MD5 b62bd51d2ffcfaa76c60f234f0cc2bb3 for that ZIP.

This repository includes the target annotations and exact random and grouped assignments used for the four-class experiments:

| File | Contents |
| --- | --- |
| [splits.csv](splits.csv) | All 30,943 retained photographs, source filenames and target counts. Split is the random assignment. Proposed Split is the final grouped assignment. |
| [annotations.csv.gz](annotations.csv.gz) | One CSV row per retained image with the original ZIP member, its CRC32 and the converted YOLO labels. Empty label cells identify the 11,724 background examples. |
| [similarity_groups.csv](similarity_groups.csv) | Membership of the 129 verified similarity groups used to keep related scenes together. |
| [examples](examples/) | Small sample for inspecting the file format and testing the app. Source filenames are recorded in SOURCES.txt. |

Extract the outer publisher ZIP once. Find the directory containing China_Drone.zip, China_MotorBike.zip, Czech.zip, India.zip, Japan.zip, Norway.zip and United_States.zip. Keep these seven inner archives zipped. From the repository root, substitute that directory for D:/RDD2022:

```powershell
python -m scripts.restore_rdd2022 --archives D:/RDD2022 --partition grouped
python -m scripts.restore_rdd2022 --archives D:/RDD2022 --partition random
python -m unittest discover -s tests -v
```

Each restore reads only the selected members, checks their CRCs and writes a new dataset directory. The grouped output is dataset/roadsense_yolo_grouped (24,888 train, 3,024 validation, 3,031 test). The random output is dataset/roadsense_yolo (24,752 train, 3,091 validation, 3,100 test). Both contain the same 45,585 labeled boxes. Use --output to restore elsewhere. The separate scripts/build_yolo_dataset.py converter can audit eligibility directly from unpacked images and XML.

RDD2022 images are credited to Deeksha Arya and co-authors, as listed in the [official release](https://doi.org/10.6084/m9.figshare.21431547.v1). The [authors' image distribution terms](https://github.com/sekilab/RoadDamageDetector#download-road-damage-dataset) specify [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The example pixels are copied as released. RoadSense AI converted the target boxes to normalised YOLO coordinates, filtered the data and assigned splits. Those adapted labels and accompanying RDD data in this directory are shared under CC BY-SA 4.0.

## Other data used by the photo models

Place the downloaded archives under dataset/ with the filenames below. Each link points to the dataset publisher. The listed SHA-256 values identify the exact archive bytes used in the recorded run.

| Source | Local archive | Role | SHA-256 |
| --- | --- | --- | --- |
| [Internet road photos](https://www.kaggle.com/datasets/atulyakumar98/pothole-detection-dataset) | pothole-scenes.zip | 679 retained normal-road and pothole photos | 269bf7e9ae4d20140d3f2c25e74f78c45e097e030856e4b64dfc4dac4b5e11f8 |
| [Brazilian Road Traversing Knowledge](https://data.mendeley.com/datasets/hssswvmjwf/1) | RTK.zip | 701 scenes with mask-derived labels | 78803e8df89eae6130139ee9c48de947edd08015fe56826c30fdacb2599841db |
| [Bangladesh road surfaces](https://data.mendeley.com/datasets/c43y93xswd/1) | bd-road-surface.zip | 3,154 source images and 6,304 source boxes for supplemental detection | d1ffe96c6abb96ccf1251fd4694ad42bfbfc52604096814a45dae5a6acaffbc0 |
| [Kent wet and dry potholes](https://data.mendeley.com/datasets/tp95cdvgm8/1) | kent-potholes.zip | Independent evaluation on 120 positive photos | a154cab487415c02269041f674e9e790b6ca61afc1c9ac417e9f1aae3e283a22 |

The [scene records](../../runs/road_scene/predictions.json) identify the source, label, capture group and split for all 1,380 scene-classifier photos. The [Bangladesh group records](../photo-assessment/bangladesh-groups.json) record the 3,153 retained Bangladesh images. The water-detector splits additionally include negative controls from the scene datasets. See [photo assessment](../../docs/PHOTO_ASSESSMENT.md) for training commands, exclusions and measured limitations.
