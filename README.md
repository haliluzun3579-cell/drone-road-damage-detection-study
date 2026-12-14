# Drone-Based Road Damage Detection for T3 Gemstone O1

This repository documents road damage detection for a downward-facing drone camera, targeting the T3 Gemstone O1 (Texas Instruments AM67A). It includes a local COCO dataset builder, YOLOX-S-Lite training work, and a deployment prototype using TI's TIDL accelerator.

The current camera-angle-mixed dataset v1 is prepared locally; no model has been trained on it. A separate YOLOX-S-Lite prototype was transferred to Gemstone O1 and connected to an IMX219 camera pipeline. The camera-only preview worked, but model-integrated detections and class labels were unreliable. TIDL accuracy, accelerator utilization, end-to-end latency, and flight readiness have not been validated. See the [Gemstone O1 deployment guide](docs/gemstone-deployment.md).

## Study status

| Stage | Status |
| --- | --- |
| RDD2022 China Drone baseline fine-tuning | Completed |
| Earlier IRD Drone + RDD2022 experiment | Completed; retained as historical work |
| Camera-angle-mixed dataset v1 | Prepared locally; 6,844 images, 464.7 MB |
| Training on camera-angle-mixed dataset v1 | Not run |
| Gemstone O1 prototype pipeline | Attempted; model output not validated |
| Camera-only preview on the project camera | Confirmed; model accuracy not evaluated |

Dataset images, annotations, manifests, model weights, and compiled artifacts are excluded from Git. The current local dataset, its manifest, source-specific COCO annotations, and quality report are under `data/camera_angle_merged_v1`.

## Camera-angle-mixed dataset v1

The local output at `data/camera_angle_merged_v1` is a COCO object-detection candidate for the existing classes: crack, pothole, and repair patch. It combines drone imagery with a vehicle-mounted source, so the combined score must not be reported as drone performance. Counts below come from the downloaded archive and the generated quality report.

| Source | Use | Images | License | Notes |
| --- | --- | ---: | --- | --- |
| [RoadDamageVision v3](https://data.mendeley.com/datasets/ypm4h4z25c/3) | Drone train/validation/test | 4,845 | CC BY 4.0 | Source splits preserved. Drone altitude and camera angle are not stated. The page describes 7,647 instances; its downloaded COCO archive contains 12,830 annotations. |
| [Road Damage Dataset](https://zenodo.org/records/18528034), linked to the Kaggle project | Auxiliary vehicle-view train/validation/test | 1,999 | CC BY 4.0 | 640×360 forward view from vehicle-mounted cameras, not drone imagery. Capture-date groups stay within one split. Manholes are not target classes. |
| [Low-altitude UAV crack masks](https://zenodo.org/records/22697998) | Excluded after visual label review | 494 pairs reviewed | Source record | Multiple inspected masks closely followed painted lane/parking lines; including them would teach false crack labels. See the local review images and `quality_report.json`. |

| Main split | Images | Boxes | Crack | Pothole | Repair patch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 5,620 | 13,645 | 6,515 | 6,144 | 986 |
| Validation | 720 | 1,768 | 894 | 692 | 182 |
| Test | 504 | 1,168 | 617 | 462 | 89 |

Use `annotations/by_source/{split}/instances_rdv_drone.json` for the drone-only baseline. Treat `kaggle_ground` as optional auxiliary training data and compare with and without it. Report results by source. There are no confirmed clean frames from the project's IMX219 camera, and the RoadDamageVision capture height is unknown; collect and annotate representative camera footage before making target-drone accuracy claims.

The builder checks image decoding, source joins, dimensions, category mappings, bounding boxes, exact duplicate images, and group leakage. It writes per-image provenance to `manifest.csv`, source-specific evaluation COCO files, and `quality_report.json`. Dataset binaries remain local and are not uploaded to GitHub.

## Earlier model baseline: RDD2022 China Drone

The model is TI EdgeAI YOLOX-S-Lite at 640 × 640 input resolution. It starts from TI's COCO-pretrained checkpoint and is fine-tuned for three classes: crack, pothole, and repair patch. The training configuration uses mixed precision, batch size 4, and validation after every epoch. The pilot ran for 30 epochs on an NVIDIA RTX 5070 Laptop GPU; early stopping did not trigger.

The baseline below was trained and evaluated on the prepared RDD2022 China Drone subset only. It is not a result for the merged dataset.

| RDD-only validation metric | Result |
| --- | ---: |
| mAP@0.50 | 0.687 |
| mAP@0.50:0.95 | 0.399 |
| mAP@0.75 | 0.401 |

These are mean average precision scores, not percentages of correctly classified images. Predictions are matched to labeled boxes using intersection over union (IoU); average precision is computed from precision and recall across confidence thresholds. The reported mAP averages the three classes. Per-class scores were not saved for this pilot. The RDD-only validation subset contains just 24 pothole boxes in 16 images, so its aggregate score does not establish reliable pothole detection. Per-epoch measurements are in [training/results/metrics.csv](training/results/metrics.csv).

The source RDD China Drone images are 512 × 512. Training at 640 × 640 resizes the images and does not create new image detail.

## Earlier RDD + IRD experiment (historical)

The combined dataset uses only the drone subset of each source:

| Source | Images | Classes used | Source license |
| --- | ---: | --- | --- |
| [RDD2022 China Drone](https://github.com/sekilab/RoadDamageDetector) | 2,401 | D00, D10, D20, Block crack → crack; D40 → pothole; Repair → repair patch | CC BY-SA 4.0 |
| [IRD-Dataset Drone](https://zenodo.org/records/21370736) | 2,162 | D00, D10, D20 → crack; D40 → pothole | CC BY 4.0 |

IRD class 4, SpeedBump, is not a target class. Images with no remaining target boxes are retained as background examples. Boxes are converted to COCO format, and source image names and licenses are recorded in the local manifest.

| Split | Images | Boxes | Crack boxes | Pothole boxes | Repair patch boxes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 3,409 | 6,222 | 5,319 | 291 | 612 |
| Validation | 832 | 1,161 | 892 | 112 | 157 |
| Test | 322 | 491 | 335 | 156 | 0 |

RDD images retain the prepared source train and validation split; this RDD subset has no labeled test set. IRD images are split into train, validation, and test groups using connected geographic grid cells from the released GPS metadata, so neighboring grid cells remain in the same split. The resulting IRD split contains 1,488 train, 352 validation, and 322 test images. The test split is IRD-only and contains no repair-patch examples. Results on it will therefore measure transfer to held-out IRD locations, not performance on every class or on the project's own flight imagery.

The two datasets use different cameras, locations, resolutions, and annotation protocols. The merged set increases available examples but does not make the sources visually identical. A selected IRD image inspected during preparation was markedly underexposed; exposure, motion blur, altitude, camera optics, and local road appearance remain important transfer risks. Evaluation on the chosen project camera and representative flight conditions is still required.

## Reproduce the current dataset preparation

The current builder uses two local source archives: RoadDamageVision v3 and the vehicle-view Road Damage Dataset linked to the Kaggle project. By default, it expects:

- `data/raw_camera_angle_rebuild/kaggle_zenodo_18528034/data.zip`
- `data/raw_camera_angle_rebuild/roaddamagevision_mendeley_v3/china_spain_uav.v2i.coco.zip`

After placing the archives at those paths, run from the repository root:

~~~bash
python -m pip install Pillow
python training/prepare_camera_angle_dataset.py
~~~

The output is `data/camera_angle_merged_v1`. The script validates the source archives, annotations, image paths, split groups, and duplicates; it refuses to overwrite an existing output. It only prepares data and does not train a model. The low-altitude mask dataset is reviewed but excluded; the decision and local evidence paths are recorded in `quality_report.json` and `docs/dataset-selection.md`.

The current training launcher defaults to the earlier `final_training_dataset_v2` path. It has not been configured or validated for `data/camera_angle_merged_v1`. Do not use it to train the new dataset until its paths, COCO configuration, source-specific evaluation, and class mappings have been updated and reviewed.

## Historical RDD + IRD preparation recipe

The commands below reproduce the earlier RDD+IRD candidate dataset, not the current camera-angle-mixed dataset. Download the RDD2022 China Drone archive from the [official RDD2022 repository](https://github.com/sekilab/RoadDamageDetector) and the two IRD drone-image archives, bounding-box labels, and GPS metadata from the [IRD-Dataset Zenodo record](https://zenodo.org/records/21370736). Follow each source's attribution and license terms; see [DATA_LICENSES.md](DATA_LICENSES.md).

From the repository root in a Bash shell, prepare the RDD COCO subset:

~~~bash
python training/prepare_rdd2022_coco.py \
  --archive /path/to/RDD2022_China_Drone.zip \
  --output "$HOME/datasets/rdd2022_coco"
~~~

Then create the combined local dataset:

~~~bash
python training/prepare_merged_coco.py \
  --rdd-coco "$HOME/datasets/rdd2022_coco" \
  --ird-images-part1 /path/to/IRD-Dataset_v1.0.0_images_Drone_part1.zip \
  --ird-images-part2 /path/to/IRD-Dataset_v1.0.0_images_Drone_part2.zip \
  --ird-labels /path/to/IRD-Dataset_v1.0.0_labels_bbox.zip \
  --ird-gps /path/to/IRD-Dataset_v1.0.0_gps_metadata.zip \
  --output "$HOME/datasets/merged-road-damage"
~~~

The merger checks archive joins, image dimensions, category mappings, and bounding boxes. It writes the COCO annotations, source manifest, and summary into a new output directory and refuses to overwrite an existing output. The manifest includes source identifiers and the GPS metadata supplied by IRD; keep the generated dataset local unless redistribution complies with both source licenses.

## Historical YOLOX-S-Lite training setup

Training uses TI EdgeAI-TensorLab r11.0 and its edgeai-mmdetection training code. Follow the [TI EdgeAI-TensorLab documentation](https://github.com/TexasInstruments/edgeai-tensorlab) to obtain the matching repository, environment, and official COCO-pretrained YOLOX-S-Lite checkpoint. The scripts were prepared for the project's r11.0 setup; a different TensorLab or PyTorch version may require compatibility changes.

The ONNX/TIDL export script also needs `aenum==3.1.15`. Install the small extra in the existing venv with `uv pip install --python "$HOME/.venvs/gemstone-train/bin/python" -r training/requirements-export.txt` if it is not already present.

The launcher and model configuration default to the earlier `final_training_dataset_v2` output. They have not been configured or validated for `data/camera_angle_merged_v1`. The command below is retained as a record of the old setup; running it does not train on the current dataset:

~~~bash
export TI_MMDET_ROOT="$HOME/edgeai-tensorlab-r11.0/edgeai-mmdetection"
bash ./training/run_training.sh
~~~

The training script streams progress in the terminal, reports losses during training, and runs validation after each epoch. It uses a maximum of 100 epochs, a minimum of 30 epochs, and early stopping after 15 consecutive validation checks without at least 0.001 mAP@0.50 improvement. The best validation mAP@0.50 checkpoint is retained. Checkpoints and detailed logs are written under ROAD_DAMAGE_WORK_DIR. The held-out test split is evaluated separately; it contains no `repair_patch` boxes, so no test AP can be reported for that class.

After training, use `training/evaluate_test.sh` to evaluate the held-out test split and save prediction visualizations, `training/infer_image.sh` to inspect a local image, and `training/export_merged_onnx.sh` to export the selected checkpoint to TI's ONNX plus TIDL metadata format. These commands are separate from training; the export is not yet a Gemstone-compiled model. Compilation and accelerator benchmarking must use the exact Gemstone O1 software release.

The evaluation, inference, and export scripts enable PyTorch's compatibility path for MMEngine 0.10 checkpoints. `.pth` files use Python serialization, so only pass checkpoints from a source you trust.

## Historical RDD + IRD training run

The first local fine-tuning run used TI YOLOX-S-Lite at 640 × 640, initialized from the COCO-compatible checkpoint. It ran for 89 epochs and stopped when the configured early-stopping patience was exhausted. The best raw validation mAP@0.50 checkpoint was saved at epoch 75: mAP@0.50 **0.501**, mAP@0.50:0.95 **0.283**. Per-epoch validation results are available in [the metrics CSV](training/results/merged_road_damage_20261212_val_metrics.csv).

The combined validation result hides a major source gap. The 832-image validation split contains 480 RDD images and 352 IRD images. Evaluating those subsets separately with the selected checkpoint gave mAP@0.50 **0.689** on RDD and **0.113** on IRD. The held-out test split contains 322 GPS-separated IRD drone images and 491 annotations; it scored mAP@0.50 **0.086** and mAP@0.50:0.95 **0.039**. Test AP@0.50 was **0.094** for cracks and **0.078** for potholes. IRD has no repair-patch annotations, so that class cannot be evaluated on this test split. The source-specific validation numbers are diagnostic subsets of the validation data, not an independent benchmark.

These results show poor transfer to unseen IRD locations. The model is **not ready for drone deployment**; the combined validation score is not a reliable estimate of performance on the intended drone data. The run was trained and tested on the development PC, not on the Gemstone board. The selected checkpoint is saved locally under `ROAD_DAMAGE_WORK_DIR`; model and dataset binaries are not committed to this repository.

## Gemstone O1 deployment plan

TI lists YOLOX-S-Lite among its edge AI object-detection models. A recent independent Gemstone O1 study reports 34.6 ms for YOLOX-S-Lite at 640 × 640 on one C7x accelerator and reports a 71× speedup over its CPU measurement. These are results reported by that study; they are not measurements of this project's fine-tuned checkpoint or end-to-end camera pipeline.

The deployment target is to run neural-network inference on the AM67A C7x/MMA accelerator using TI's TIDL toolchain, while keeping ArduPilot and camera handling responsive. The proposed resource plan reserves two A53 cores for ArduPilot, uses the other two A53 cores for camera input, preprocessing, postprocessing, and messaging, and runs inference on a C7x/MMA accelerator. This allocation is a design target and has not been measured on the integrated system.

The selected fine-tuned checkpoint was exported locally through TI's exporter to a 640 × 640 ONNX graph and TIDL `prototxt` metadata. The exporter validated the graph, and a separate ONNX Runtime CPU smoke test produced finite outputs for a test image. This is an export check, not a Gemstone benchmark. The repository does not include model binaries. The ONNX graph has not been compiled or quantized for the exact Gemstone O1 software release; compiled-model accuracy, accelerator latency, CPU load, memory use, and camera-to-result latency remain unmeasured. The poor held-out IRD result must be addressed before deployment work is treated as successful.

## Repository contents

- [training/prepare_rdd2022_coco.py](training/prepare_rdd2022_coco.py): converts the RDD China Drone VOC annotations to the project's three-class COCO format.
- [training/prepare_merged_coco.py](training/prepare_merged_coco.py): merges prepared RDD COCO data with the IRD Drone subset and creates spatially grouped IRD splits.
- [training/prepare_camera_angle_dataset.py](training/prepare_camera_angle_dataset.py): prepares the current local COCO dataset from RoadDamageVision v3 and the vehicle-view source; validates it and records excluded-source review notes without starting training.
- [training/prepare_final_dataset.py](training/prepare_final_dataset.py): superseded candidate builder from an earlier dataset-selection stage; it is not the current dataset builder.
- [docs/dataset-selection.md](docs/dataset-selection.md): documents selected sources, split policy, and the low-altitude mask exclusion.
- [docs/gemstone-deployment.md](docs/gemstone-deployment.md): English deployment steps and troubleshooting notes for the Gemstone O1 prototype.
- [training/final_dataset_audit.ipynb](training/final_dataset_audit.ipynb): repeatable checks for file presence, COCO schema, box geometry, split/source counts, and group leakage.
- [training/build_merged_config.py](training/build_merged_config.py): builds the resolved three-class TI YOLOX-S-Lite configuration for this dataset.
- [training/ti_yolox_s_lite_rdd2022.py](training/ti_yolox_s_lite_rdd2022.py): TI YOLOX-S-Lite fine-tuning configuration. Data and work paths are configurable through environment variables.
- [training/run_training.sh](training/run_training.sh): checkpoint preparation and visible-terminal training launcher.
- [training/evaluate_test.sh](training/evaluate_test.sh): evaluates the held-out test split and saves visualizations and predictions.
- [training/infer_image.sh](training/infer_image.sh): saves detections for a local image using the selected checkpoint.
- [training/export_merged_onnx.sh](training/export_merged_onnx.sh): exports a selected checkpoint through TI's YOLOX ONNX/TIDL metadata path.
- [training/prepare_ti_checkpoint.py](training/prepare_ti_checkpoint.py): adapts compatible COCO checkpoint tensors to the configured model.
- [training/ti_compat/sitecustomize.py](training/ti_compat/sitecustomize.py): narrow compatibility bridge for the pinned TI r11.0 and PyTorch 2.9 setup.
- [training/ti_early_stop.py](training/ti_early_stop.py): validation mAP patience callback.
- [training/results/metrics.csv](training/results/metrics.csv): per-epoch measurements from the RDD-only baseline.
- [training/results/merged_road_damage_20261212_val_metrics.csv](training/results/merged_road_damage_20261212_val_metrics.csv): per-epoch class and overall validation metrics from the first merged-dataset run.
- [CITATION.cff](CITATION.cff): citation metadata for this repository.
- [DATA_LICENSES.md](DATA_LICENSES.md): source dataset licenses, attribution, and use notes.

## Citation

For academic or student work based on this repository, cite the project and the upstream sources that supplied the data and model tooling. The repository citation metadata is in [CITATION.cff](CITATION.cff).

## License and contact

Original project code is licensed under the MIT License in [LICENSE](LICENSE). That license does not replace or relicense the third-party datasets, pretrained checkpoints, or TI software. Their original terms continue to apply.

For individual-use questions, collaboration, or commercial integration support, contact [haliluzun3579@gmail.com](mailto:haliluzun3579@gmail.com). The MIT License permits use of the original project code subject to its terms; contacting the author does not grant additional rights to the datasets or other third-party materials.

## References

1. Ahmed, Z. J., & Khafaji, H. K. (2026). *IRD-dataset: a multi-source Iraqi road defect dataset for detection, segmentation, and GPS-based mapping*. Data in Brief, 69, 113250. [Article DOI](https://doi.org/10.1016/j.dib.2026.113250); [dataset DOI](https://doi.org/10.5281/zenodo.21370736).
2. Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2022). *RDD2022: A multi-national image dataset for automatic Road Damage Detection*. [arXiv:2209.08538](https://arxiv.org/abs/2209.08538); [official dataset repository](https://github.com/sekilab/RoadDamageDetector).
3. Gündüz, K. A. (2026). *Bringing Up a Linux-Based Autopilot on a Domestic Edge-AI Board: Integration Pitfalls and Flight-Oriented Hardening of ArduPlane on the T3 Gemstone O1 (TI AM67A)*. International Journal of Advanced Natural Sciences and Engineering Researches, 10(12), 155–164. [Article and reported Gemstone benchmark](https://as-proceeding.com/index.php/ijanser/article/view/3350).
4. Texas Instruments. [EdgeAI-TensorLab](https://github.com/TexasInstruments/edgeai-tensorlab) and [EdgeAI Model Zoo: object detection](https://github.com/TexasInstruments/edgeai-modelzoo/blob/main/models/vision/detection/readme.md).
5. Zendron, L. A. S., & Leithardt, V. R. Q. (2026). *RoadDamageVision: Annotated Dataset of Road Damage Images*, version 3. [Mendeley Data](https://doi.org/10.17632/ypm4h4z25c.3).
6. Giordani, E., Arcioni, L., Gil-Martín, M., & Marini, M. R. (2026). *Road Damage Dataset: Potholes, Cracks and Manholes*. [Zenodo record 18528034](https://doi.org/10.5281/zenodo.18528034).

