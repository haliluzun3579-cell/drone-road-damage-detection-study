"""Keep only shape-compatible COCO tensors for TI YOLOX-S-Lite fine-tuning."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from mmengine.config import Config
from mmengine.utils import import_modules_from_strings
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    import_modules_from_strings(**cfg.custom_imports)
    register_all_modules(init_default_scope=True)
    model = MODELS.build(cfg.model)
    target = model.state_dict()

    original = torch.load(args.source, map_location="cpu", weights_only=False)
    source_state = original["state_dict"]
    compatible = {
        key: value
        for key, value in source_state.items()
        if key in target and tuple(value.shape) == tuple(target[key].shape)
    }
    missing_target = [key for key in target if key not in compatible]
    mismatched = [
        key
        for key, value in source_state.items()
        if key in target and tuple(value.shape) != tuple(target[key].shape)
    ]

    match_ratio = len(compatible) / max(len(target), 1)
    expected_fresh_prefix = "bbox_head.multi_level_conv_cls."
    unexpected_missing = [
        key for key in missing_target if not key.startswith(expected_fresh_prefix)
    ]
    unexpected_mismatched = [
        key for key in mismatched if not key.startswith(expected_fresh_prefix)
    ]
    if match_ratio < 0.90 or unexpected_missing or unexpected_mismatched:
        raise RuntimeError(
            "Checkpoint does not match the expected YOLOX-S-Lite transfer pattern; "
            f"{len(compatible)}/{len(target)} tensors match, "
            f"unexpected missing keys={unexpected_missing}, "
            f"unexpected shape mismatches={unexpected_mismatched}. Refusing to train."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "meta": original.get("meta", {}),
            "state_dict": compatible,
        },
        args.output,
    )
    print(f"Model tensors: {len(target)}")
    print(f"Loaded compatible COCO tensors: {len(compatible)} ({match_ratio:.1%})")
    print(
        "Fresh class-specific tensors: "
        f"{len(set(missing_target) | set(mismatched))} "
        f"({', '.join(sorted(set(missing_target) | set(mismatched)))})"
    )
    print(f"Filtered checkpoint: {args.output} ({args.output.stat().st_size / 1024**2:.1f} MiB)")


if __name__ == "__main__":
    main()

