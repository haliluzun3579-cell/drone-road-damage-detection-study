"""TI YOLOX-S-Lite fine-tuning config for RDD2022 China Drone."""

import os
from pathlib import Path

ti_mmdet_root = Path(
    os.environ.get(
        "TI_MMDET_ROOT",
        str(Path.home() / "edgeai-tensorlab-r11.0" / "edgeai-mmdetection"),
    )
)
_base_ = [str(ti_mmdet_root / "configs_edgeailite/yolox/yolox_s_lite.py")]

custom_imports = dict(imports=["ti_early_stop"], allow_failed_imports=False)

classes = ("crack", "pothole", "repair_patch")
data_root = os.environ.get(
    "ROAD_DAMAGE_DATA_ROOT",
    os.environ.get("RDD2022_DATA_ROOT", str(Path.home() / "datasets" / "rdd2022_ti")),
).rstrip("/") + "/"
work_dir = os.environ.get(
    "ROAD_DAMAGE_WORK_DIR",
    os.environ.get("RDD2022_WORK_DIR", str(Path.home() / "training_runs" / "road-damage-yolox-s-lite")),
)
load_from = os.environ.get(
    "RDD2022_PRETRAINED", str(Path(work_dir) / "pretrained_compatible.pth")
)
resume = False
export_onnx_model = False  # Export separately after selecting the best checkpoint.

model = dict(bbox_head=dict(num_classes=len(classes)))

train_dataloader = dict(
    batch_size=4,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=True),
    # Keep TI's MultiImageMixDataset and augmentation pipeline from the base.
    dataset=dict(
        dataset=dict(
            data_root=data_root,
            ann_file="annotations/instances_train.json",
            data_prefix=dict(img="train/"),
            metainfo=dict(classes=classes),
        )
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        data_root=data_root,
        ann_file="annotations/instances_val.json",
        data_prefix=dict(img="val/"),
        metainfo=dict(classes=classes),
    ),
)
test_dataloader = val_dataloader
val_evaluator = dict(
    type="CocoMetric",
    ann_file=data_root + "annotations/instances_val.json",
    metric="bbox",
    backend_args=None,
)
test_evaluator = val_evaluator

# Small local pilot: batch 4 at 640x640 on the 8 GB RTX 5070 Laptop GPU.
max_epochs = 30
num_last_epochs = 5
train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=max_epochs, val_interval=1)
optim_wrapper = dict(optimizer=dict(lr=0.001))
param_scheduler = [
    dict(
        type="mmdet.QuadraticWarmupLR",
        by_epoch=True,
        begin=0,
        end=1,
        convert_to_iter_based=True,
    ),
    dict(
        type="CosineAnnealingLR",
        eta_min=0.001 * 0.05,
        begin=1,
        T_max=max_epochs - num_last_epochs - 1,
        end=max_epochs - num_last_epochs,
        by_epoch=True,
        convert_to_iter_based=True,
    ),
    dict(
        type="ConstantLR",
        by_epoch=True,
        factor=1,
        begin=max_epochs - num_last_epochs,
        end=max_epochs,
    ),
]

default_hooks = dict(
    checkpoint=dict(
        interval=1,
        max_keep_ckpts=3,
        save_best="coco/bbox_mAP_50",
        rule="greater",
    ),
    logger=dict(interval=50),
)

custom_hooks = [
    dict(type="YOLOXModeSwitchHook", num_last_epochs=num_last_epochs, priority=48),
    dict(type="SyncNormHook", priority=48),
    dict(
        type="EMAHook",
        ema_type="ExpMomentumEMA",
        momentum=0.0001,
        update_buffers=True,
        priority=49,
    ),
    dict(
        type="ValidationPatienceHook",
        metric="coco/bbox_mAP_50",
        patience=8,
        min_epochs=15,
        min_delta=0.0001,
        priority="LOW",
    ),
]
