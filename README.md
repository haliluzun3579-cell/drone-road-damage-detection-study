# Drone-Based Road Damage Detection for T3 Gemstone O1

This repository documents a reproducible study of road damage detection from downward-facing drone imagery. The target deployment platform is the T3 Gemstone O1, based on the Texas Instruments AM67A. The work combines two annotated drone image sources, fine-tunes TI EdgeAI YOLOX-S-Lite, and defines a path toward deployment with the TI Deep Learning (TIDL) accelerator.

The current results are software-training results. The combined dataset has been prepared locally, but a model has not yet been trained on it. The project model has not been compiled with TIDL or benchmarked on Gemstone O1, and it has not been evaluated on images from the project cameras or drone.

## Study status

| Stage | Status |
| --- | --- |
| RDD2022 China Drone baseline fine-tuning | Completed |
| IRD Drone + RDD2022 data preparation | Completed locally; reproducible with the included script |
| Training on the combined dataset | Not run |
| TIDL compilation and Gemstone O1 inference | Not run |
| Evaluation on the project drone and camera | Not run |

The local combined dataset contains 4,563 images and occupies approximately 9.9 GB. Dataset images, annotations, manifests, model weights, and compiled artifacts are excluded from this repository.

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

## Data sources and merged dataset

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

Set paths in the Bash shell and start training:

~~~bash
export TI_MMDET_ROOT="$HOME/edgeai-tensorlab-r11.0/edgeai-mmdetection"
export ROAD_DAMAGE_DATA_ROOT="$HOME/datasets/merged-road-damage"
export ROAD_DAMAGE_WORK_DIR="$HOME/training_runs/merged-road-damage-yolox-s-lite"
export TRAIN_VENV="$HOME/.venvs/gemstone-train"
export COCO_PRETRAINED="/path/to/yolox_s_lite_coco.pth"
./training/run_training.sh
~~~

The training script streams progress in the terminal, reports losses during training, and runs validation after each epoch. Checkpoints and detailed logs are written under ROAD_DAMAGE_WORK_DIR. The configuration allows early stopping after eight consecutive validation checks without sufficient mAP@0.50 improvement, with a minimum of 15 epochs.

## Gemstone O1 deployment plan

TI lists YOLOX-S-Lite among its edge AI object-detection models. A recent independent Gemstone O1 study reports 34.6 ms for YOLOX-S-Lite at 640 × 640 on one C7x accelerator and reports a 71× speedup over its CPU measurement. These are results reported by that study; they are not measurements of this project's fine-tuned checkpoint or end-to-end camera pipeline.

The deployment target is to run neural-network inference on the AM67A C7x/MMA accelerator using TI's TIDL toolchain, while keeping ArduPilot and camera handling responsive. The proposed resource plan reserves two A53 cores for ArduPilot, uses the other two A53 cores for camera input, preprocessing, postprocessing, and messaging, and runs inference on a C7x/MMA accelerator. This allocation is a design target and has not been measured on the integrated system.

The next deployment steps are to export the selected checkpoint to a supported interchange format, compile and quantize it with the TIDL tools for the exact Gemstone software release, compare compiled-model accuracy against the PyTorch checkpoint, and measure accelerator latency, CPU load, memory use, and camera-to-result latency on the board. No exported model or TIDL artifact is currently provided.

## Repository contents

- [training/prepare_rdd2022_coco.py](training/prepare_rdd2022_coco.py): converts the RDD China Drone VOC annotations to the project's three-class COCO format.
- [training/prepare_merged_coco.py](training/prepare_merged_coco.py): merges prepared RDD COCO data with the IRD Drone subset and creates spatially grouped IRD splits.
- [training/ti_yolox_s_lite_rdd2022.py](training/ti_yolox_s_lite_rdd2022.py): TI YOLOX-S-Lite fine-tuning configuration. Data and work paths are configurable through environment variables.
- [training/run_training.sh](training/run_training.sh): checkpoint preparation and visible-terminal training launcher.
- [training/prepare_ti_checkpoint.py](training/prepare_ti_checkpoint.py): adapts compatible COCO checkpoint tensors to the configured model.
- [training/ti_early_stop.py](training/ti_early_stop.py): validation mAP patience callback.
- [training/results/metrics.csv](training/results/metrics.csv): per-epoch measurements from the RDD-only baseline.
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
