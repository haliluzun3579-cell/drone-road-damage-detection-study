# Dataset Licenses and Attribution

This repository contains project code and documentation. It does not redistribute source images, source annotations, trained checkpoints, or the locally generated dataset. The MIT license in `LICENSE` applies only to original project code; it does not change the terms for third-party data, models, or TI software.

## Sources in the current local dataset

### RoadDamageVision v3

- Dataset: [Mendeley Data, version 3](https://data.mendeley.com/datasets/ypm4h4z25c/3)
- License shown on the record: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- The record describes drone imagery from China and Spain and six road-damage labels. The local build maps the crack types to `crack`, `D40` to `pothole`, and `Repair` to `repair_patch`; the source train/validation/test partitions are preserved.
- Cite the dataset creators and the version 3 record when using this source. Do not imply that its flight altitude or camera angle is known; the record does not state them.

### Road Damage Dataset: Potholes, Cracks and Manholes

- Dataset: [Zenodo record 18528034](https://zenodo.org/records/18528034)
- License shown on the record: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- The record describes 640 × 360 road images from a moving vehicle-mounted GoPro and stationary smartphone captures, with pothole, crack, and manhole labels.
- In the local build, pothole and crack annotations are used as optional auxiliary vehicle-view training data. Manhole boxes are omitted; manhole-only images are retained as background examples. Keep this source separate when reporting drone-specific results.
- Attribute and cite the dataset creators and record when using its images or annotations.

## Reviewed source excluded from the current dataset

### Low-altitude UAV crack-mask subset

- Dataset: [Zenodo record 22697998](https://zenodo.org/records/22697998)
- The 3 m, 6 m, and 10 m image/mask pairs were reviewed but are excluded from the current detector dataset. In multiple inspected samples, masks closely followed painted road or parking markings, creating a risk of training the model to label paint as cracks.
- No images or derived annotations from this source are present in `data/camera_angle_merged_v1`. Check the record for its current terms before any future use; mask correction and a fresh label audit would be required first.

## Sources used only by historical experiments

### RDD2022 China Drone

- Dataset: [official RDD2022 repository](https://github.com/sekilab/RoadDamageDetector)
- The dataset authors state [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) for the images. Attribute the authors and follow the license, including its applicable ShareAlike conditions, when distributing adapted material.
- This is not a source in the current `camera_angle_merged_v1` dataset.

### IRD-Dataset Drone

- Dataset: [Zenodo record 21370736](https://doi.org/10.5281/zenodo.21370736)
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- This source was used in an earlier experiment and is not part of the current `camera_angle_merged_v1` dataset. Cite the dataset and its associated article when reusing it.

## Attribution and reuse

For academic or student work, cite this repository and every upstream dataset actually used. Follow each source's own attribution and license terms. The combined local dataset does not create a new license or grant rights beyond the upstream sources. Review the upstream records before redistribution or commercial use; contact [haliluzun3579@gmail.com](mailto:haliluzun3579@gmail.com) for project questions. Contacting the project author does not replace an upstream license or grant additional rights.

