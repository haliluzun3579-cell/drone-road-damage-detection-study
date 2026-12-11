#!/usr/bin/env python3
"""LEGACY DRAFT — do not use for the Gemstone-targeted training run.

This is the upstream Megvii YOLOX-S configuration, not TI's YOLOX-S-Lite.
The Gemstone workflow should use the TI model-zoo/ModelMaker path so that
training, ONNX export, and TIDL compilation stay aligned.
"""
from pathlib import Path

from yolox.exp import Exp as BaseExp


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Exp(BaseExp):
    def __init__(self):
        super().__init__()

        # YOLOX-S: depth=0.33, width=0.50; keep this aligned with yolox_s.pth.
        self.depth = 0.33
        self.width = 0.50
        self.num_classes = 3

        self.data_dir = str(PROJECT_ROOT / "data" / "rdd2022_coco")
        self.train_ann = "instances_train2017.json"
        self.val_ann = "instances_val2017.json"

        # Pilot run settings for the RTX 5070 Laptop GPU (8 GB VRAM).
        self.input_size = (640, 640)
        self.test_size = (640, 640)
        self.max_epoch = 50
        self.warmup_epochs = 2
        self.no_aug_epochs = 5
        self.eval_interval = 1
        self.print_interval = 20
        self.data_num_workers = 4
        self.multiscale_range = 0
        self.save_history_ckpt = True
        self.seed = 42

        # Keep texture detail in cracks; moderate mosaic, no mixup.
        self.mosaic_prob = 0.5
        self.mixup_prob = 0.0
        self.enable_mixup = False
        self.flip_prob = 0.5
        self.hsv_prob = 0.5
        self.degrees = 2.0
        self.translate = 0.05
        self.mosaic_scale = (0.5, 1.5)
        self.shear = 0.0
