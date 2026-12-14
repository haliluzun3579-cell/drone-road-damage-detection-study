# Drone-Based Road Damage Detection for T3 Gemstone O1

This repository documents a reproducible study of road damage detection from downward-facing drone imagery. The target deployment platform is the T3 Gemstone O1, based on the Texas Instruments AM67A. The work curates four public drone-image sources, fine-tunes TI EdgeAI YOLOX-S-Lite, and defines a path toward deployment with the TI Deep Learning (TIDL) accelerator.

The current curated-v2 results are software-training results; that dataset has not yet been used to train a model. A separate YOLOX-S-Lite deployment prototype was transferred to Gemstone O1 and connected to an IMX219 camera pipeline. The camera-only preview worked, but the model-integrated stream showed unreliable boxes and undefined class labels. TIDL accuracy, accelerator utilization, and end-to-end latency were not validated. See the [Gemstone O1 deployment guide](docs/gemstone-deployment.md); its prototype is not evidence that the curated-v2 model is deployed or flight-ready.

## Study status

| Stage | Status |
| --- | --- |
| RDD2022 China Drone baseline fine-tuning | Completed |
| Earlier IRD Drone + RDD2022 experiment | Completed; retained as historical work |
| Curated multi-source dataset v2 | Prepared locally; reproducible with the included script |
| Training on curated dataset v2 | Not run |
| Gemstone O1 prototype pipeline | Attempted; model output not validated |
| Camera-only preview on the project camera | Confirmed; model accuracy not evaluated |

The curated dataset contains 6,149 main-split images and a separate 322-image IRD evaluation set (6,471 images total, about 11.7 GiB). Dataset images, annotations, manifests, model weights, and compiled artifacts are excluded from this repository. The generated dataset card, manifest, and quality report are available inside the local `data/final_training_dataset_v2` output.

## Curated multi-source dataset v2

The local output at `data/final_training_dataset_v2` is a COCO object-detection dataset for the existing three-class YOLOX-S-Lite configuration. Source samples were checked for duplicates, format and label issues; selection rules and visual spot checks are recorded below and in the local quality report:

| Source | Use | Images | License | Notes |
| --- | --- | ---: | --- | --- |
| [RDD2022 China Drone](https://github.com/sekilab/RoadDamageDetector) | Train and validation | 2,401 | CC BY-SA 4.0 | Original split preserved; duplicates in the raw archive and old merge counted once. |
| [MRDD](https://doi.org/10.5281/zenodo.15647607), drone asphalt/concrete | Train, validation, and test | 1,414 | CC BY 4.0 | XML labels used; only Crack/Repair-only images retained. Pothole annotations were quarantined after visual spot checks found many covers or ambiguous regions. |
| [Low-altitude UAV crack masks](https://doi.org/10.5281/zenodo.22697998) | Train, validation, and test | 494 | CC BY 4.0 | Official 3 m, 6 m, and 10 m split retained; crack masks converted to detector boxes. |
| [IRD Drone](https://doi.org/10.5281/zenodo.21370736) | Train, validation, and separate external evaluation | 2,162 | CC BY 4.0 | Existing GPS-spatial split preserved. The test portion was already used in an earlier exploratory evaluation and is not a blind benchmark. |

| Main split | Images | Boxes | Crack | Pothole | Repair patch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 4,747 | 12,172 | 10,550 | 291 | 1,331 |
| Validation | 1,067 | 2,272 | 1,979 | 112 | 181 |
| Test | 335 | 1,267 | 1,031 | 0 | 236 |
| IRD external set | 322 | 491 | 335 | 156 | 0 |

This is a reproducible, curated training candidate, not yet a field-ready dataset. **Pothole coverage is still limited:** train/validation contain 291/112 boxes, mostly from RDD and IRD; the main MRDD/UAV test split has none. The earlier model transferred poorly to held-out IRD locations, so adding IRD images addresses class scarcity but does not prove better target-camera performance. The 3–10 m UAV contribution is crack-only and its source masks were converted into connected-component boxes; one continuous crack can become multiple boxes. MRDD capture height is not recorded. The sources also lack enough confirmed clean frames from the project's camera to measure false alarms reliably. Collect and annotate representative target-camera footage before making deployment or accuracy claims. The separate IRD test can be reported as source-transfer diagnostics, but is not blind because it informed the earlier exploratory run.

The preparation script checks image/mask joins, dimensions, binary masks, class mappings, box geometry, and source split membership. The local output includes per-image provenance in `manifest.csv` and a machine-readable `quality_report.json`. The repeatable audit notebook is [training/final_dataset_audit.ipynb](training/final_dataset_audit.ipynb). Dataset binaries remain local and are not uploaded to GitHub.

## Model and training baseline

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

## Reproduce data preparation

The curated v2 builder expects the already prepared RDD and IRD COCO directories plus the two downloaded archives at the default paths in `data/`. With those files present, reproduce the curated dataset with:

~~~bash
python training/prepare_final_dataset.py
~~~

The output is `data/final_training_dataset_v2`; it refuses to overwrite a populated output directory. To store the dataset on the WSL filesystem for training, copy this directory to `~/datasets/final_training_dataset_v2` or set `ROAD_DAMAGE_DATA_ROOT` to its location. The launcher and config now default to that curated-data path.

For the earlier RDD+IRD preparation described below, download the sources and follow these commands:

Download the RDD2022 China Drone archive from the [official RDD2022 repository](https://github.com/sekilab/RoadDamageDetector) and the two IRD drone-image archives, bounding-box labels, and GPS metadata from the [IRD-Dataset Zenodo record](https://zenodo.org/records/21370736). Follow each source's attribution and license terms; see [DATA_LICENSES.md](DATA_LICENSES.md).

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

## Fine-tune YOLOX-S-Lite

Training uses TI EdgeAI-TensorLab r11.0 and its edgeai-mmdetection training code. Follow the [TI EdgeAI-TensorLab documentation](https://github.com/TexasInstruments/edgeai-tensorlab) to obtain the matching repository, environment, and official COCO-pretrained YOLOX-S-Lite checkpoint. The scripts were prepared for the project's r11.0 setup; a different TensorLab or PyTorch version may require compatibility changes.

The ONNX/TIDL export script also needs `aenum==3.1.15`. Install the small extra in the existing venv with `uv pip install --python "$HOME/.venvs/gemstone-train/bin/python" -r training/requirements-export.txt` if it is not already present.

The launcher defaults to the prepared WSL dataset, work directory, and the COCO-initialized TI checkpoint already present from the earlier RDD-only pilot. Override these values only if your local paths differ. Start training by running:

~~~bash
export TI_MMDET_ROOT="$HOME/edgeai-tensorlab-r11.0/edgeai-mmdetection"
bash ./training/run_training.sh
~~~

The training script streams progress in the terminal, reports losses during training, and runs validation after each epoch. It uses a maximum of 100 epochs, a minimum of 30 epochs, and early stopping after 15 consecutive validation checks without at least 0.001 mAP@0.50 improvement. The best validation mAP@0.50 checkpoint is retained. Checkpoints and detailed logs are written under ROAD_DAMAGE_WORK_DIR. The held-out test split is evaluated separately; it contains no `repair_patch` boxes, so no test AP can be reported for that class.

After training, use `training/evaluate_test.sh` to evaluate the held-out test split and save prediction visualizations, `training/infer_image.sh` to inspect a local image, and `training/export_merged_onnx.sh` to export the selected checkpoint to TI's ONNX plus TIDL metadata format. These commands are separate from training; the export is not yet a Gemstone-compiled model. Compilation and accelerator benchmarking must use the exact Gemstone O1 software release.

The evaluation, inference, and export scripts enable PyTorch's compatibility path for MMEngine 0.10 checkpoints. `.pth` files use Python serialization, so only pass checkpoints from a source you trust.

## Initial merged-dataset run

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
- [training/prepare_final_dataset.py](training/prepare_final_dataset.py): inspects and curates RDD2022, MRDD, low-altitude UAV masks, and a separate IRD evaluation set into a local COCO dataset; it does not train a model.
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

