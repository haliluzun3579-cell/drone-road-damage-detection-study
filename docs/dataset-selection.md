# Dataset Selection and Quality Review

## Current local dataset

`data/camera_angle_merged_v1` is a local COCO object-detection dataset for `crack`, `pothole`, and `repair_patch`. It was prepared from two sources:

| Source | View | Images | Role |
| --- | --- | ---: | --- |
| [RoadDamageVision v3](https://data.mendeley.com/datasets/ypm4h4z25c/3) | Drone aerial imagery from China and Spain; altitude and camera angle are not reported | 4,845 | Primary aerial source; original train/validation/test partitions preserved |
| [Road Damage Dataset](https://zenodo.org/records/18528034) | Forward-facing vehicle view and stationary phone images; source reports 640 × 360 images | 1,999 | Optional auxiliary view-domain source; manholes are not target classes |

The source records report different annotation totals for RoadDamageVision: the Mendeley description says 7,647 instances, while the downloaded COCO archive contains 12,830 annotations. The build uses the archive contents, preserves source-specific COCO subsets, and records the discrepancy in `quality_report.json`.

## Combined split totals

| Split | Images | Boxes | Crack | Pothole | Repair patch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 5,620 | 13,645 | 6,515 | 6,144 | 986 |
| Validation | 720 | 1,768 | 894 | 692 | 182 |
| Test | 504 | 1,168 | 617 | 462 | 89 |

For a drone-only baseline, evaluate the `rdv_drone` source-specific annotation files. Treat the vehicle-view source as optional auxiliary training data and compare results with and without it. Do not report the combined test score as drone performance. Neither source establishes accuracy for the project's specific IMX219 camera or flight conditions.

## Annotation and split checks

The builder verifies image readability, COCO references, dimensions, categories, bounding-box geometry, duplicate images, and source-group separation. The final report records 6,844 unique included image hashes and zero cross-split group leaks.

The vehicle-view source contained five groups of exact duplicate frames with conflicting labels. All ten duplicate copies were removed. One zero-area target box was dropped. Forty retained boxes that extended beyond an image boundary by at most 10 pixels were clipped to the visible image. Manhole boxes were removed; manhole-only frames remain as background examples.

The low-altitude mask source contains 494 image/mask pairs across 3 m, 6 m, and 10 m subsets. It was not merged into the detector dataset. Thirteen samples were visually reviewed; multiple masks followed painted lane or parking markings, so these labels could teach paint as cracks. Review images and sample IDs are stored locally under `data/quality_review/` and recorded in the dataset quality report. Reconsider the source only after correcting the masks and repeating a blind audit.

## Rebuild locally

Place the two included source archives at the paths listed in the root README and run:

~~~bash
python training/prepare_camera_angle_dataset.py
~~~

The builder creates `data/camera_angle_merged_v1`. It prepares and audits data only; it does not start training. Dataset images and generated annotations are excluded from Git. See [DATA_LICENSES.md](../DATA_LICENSES.md) before reusing or redistributing any source material.

