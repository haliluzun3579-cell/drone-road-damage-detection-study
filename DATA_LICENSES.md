# Dataset licenses and attribution

This repository contains code and documentation for preparing a local curated dataset. It does not redistribute the source images, source annotations, trained checkpoints, or generated dataset. The local manifest and COCO annotations retain source identifiers and license information.

## RDD2022 China Drone

- Source: [official RDD2022 repository](https://github.com/sekilab/RoadDamageDetector)
- Data paper: Arya et al. (2022), [RDD2022: A multi-national image dataset for automatic Road Damage Detection](https://arxiv.org/abs/2209.08538)
- Image license stated by the dataset authors: [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/)
- The source images and annotations must be attributed to their authors. If adapting or redistributing RDD images or annotations, follow the CC BY-SA 4.0 terms, including the applicable ShareAlike condition.

## IRD-Dataset Drone

- Dataset record: [Zenodo DOI 10.5281/zenodo.21370736](https://doi.org/10.5281/zenodo.21370736)
- Data article: Ahmed and Khafaji (2026), [Data in Brief, 69, 113250](https://doi.org/10.1016/j.dib.2026.113250)
- Dataset license: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- Attribute the dataset authors and cite the article and dataset record when using this source. The curated v2 uses the pre-existing spatial train/validation partitions for training and validation; its separate test partition is retained for source-transfer diagnostics only.

## MRDD (Multi-Resolution Road Damage Dataset)

- Dataset record: [Zenodo DOI 10.5281/zenodo.15647607](https://doi.org/10.5281/zenodo.15647607)
- Data article: [Automation in Construction article DOI 10.1016/j.autcon.2026.106874](https://doi.org/10.1016/j.autcon.2026.106874)
- Dataset license: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- Cite the authors and dataset record. The curated v2 uses drone asphalt/concrete images and source VOC XML labels for Crack and Repair only. MRDD Pothole labels were excluded after visual spot checks found many boxes on covers or ambiguous regions.

## Low-altitude UAV crack masks (3 m, 6 m, and 10 m)

- Dataset record: [Zenodo DOI 10.5281/zenodo.22697998](https://doi.org/10.5281/zenodo.22697998)
- Dataset license: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- Cite the dataset authors and record. The source provides binary segmentation masks; the project's COCO boxes are derived by converting connected mask components. They are modified annotations and may split one continuous crack into multiple boxes.

## Combined local dataset

The curated local v2 contains material derived from RDD2022, MRDD, the low-altitude UAV set, and IRD. The IRD GPS-spatial test partition remains separate from the main train/validation/test folders. The project does not apply its MIT software license to the images, labels, metadata, or model checkpoints. Each source retains its own terms, and the RDD share-alike obligation may apply to adapted RDD material. Review all applicable terms before distributing a combined or modified dataset. No dataset binaries are committed to this repository. This document does not grant rights beyond those given by the upstream sources.

For academic or student work, cite the upstream sources and this repository. For questions about collaboration or commercial integration support, contact [haliluzun3579@gmail.com](mailto:haliluzun3579@gmail.com). Contacting the project author does not replace the source licenses or grant rights to upstream content.

