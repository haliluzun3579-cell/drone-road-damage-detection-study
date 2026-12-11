"""Training/export bridges for TI edgeai-tensorlab r11.0 on PyTorch 2.9.

This file is loaded only when ``training/ti_compat`` is explicitly added to
PYTHONPATH. It maps relocated TorchScript ONNX symbols and uses torchvision's
CUDA NMS for YOLOX evaluation because the matching MMCV 2.1 CUDA wheel is not
published for PyTorch 2.9/CUDA 12.8. Other MMCV ops are import-time stubs; they
raise if a model outside the YOLOX-S-Lite path tries to execute them.

Set ``ROAD_DAMAGE_EXPORT_MODE=1`` for the TI ONNX exporter. In that mode the
bridge leaves the real TI ``mmdeploy`` package visible instead of installing
the import-only training stub.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

try:
    import torch
    import torch.onnx as _torch_onnx
    import torch.onnx._internal as _torch_onnx_internal
    from torch.onnx._internal.torchscript_exporter import _type_utils, jit_utils

    _torch_onnx_internal.jit_utils = jit_utils
    _torch_onnx._type_utils = _type_utils
    sys.modules.setdefault("torch.onnx._internal.jit_utils", jit_utils)
    sys.modules.setdefault("torch.onnx._type_utils", _type_utils)

    import mmcv
    from torchvision.ops import RoIAlign, RoIPool, batched_nms as _tv_batched_nms
    from torchvision.ops import nms as _tv_nms
    from torchvision.ops import roi_align

    ops = types.ModuleType("mmcv.ops")
    ops.__path__ = []

    def _nms(boxes, scores, iou_threshold=0.5, offset=0, **kwargs):
        keep = _tv_nms(boxes, scores, iou_threshold)
        return torch.cat((boxes[keep], scores[keep, None]), dim=1), keep

    def _batched_nms(boxes, scores, labels, nms_cfg=None, **kwargs):
        nms_cfg = nms_cfg or {}
        keep = _tv_batched_nms(
            boxes, scores, labels, nms_cfg.get("iou_threshold", 0.5)
        )
        max_num = nms_cfg.get("max_num", -1)
        if max_num is not None and max_num > 0:
            keep = keep[:max_num]
        return torch.cat((boxes[keep], scores[keep, None]), dim=1), keep

    class _UnusedMMCVOp(torch.nn.Module):
        def forward(self, *args, **kwargs):
            raise RuntimeError(
                "This MMCV op is not implemented by the YOLOX-only WSL bridge."
            )

    def _unused_function(*args, **kwargs):
        raise RuntimeError(
            "This MMCV op is not implemented by the YOLOX-only WSL bridge."
        )

    ops.nms = _nms
    ops.batched_nms = _batched_nms
    ops.roi_align = roi_align
    ops.RoIAlign = RoIAlign
    ops.RoIPool = RoIPool
    for name in (
        "CornerPool",
        "DeformConv2d",
        "MaskedConv2d",
        "ModulatedDeformConv2d",
        "MultiScaleDeformableAttention",
        "CARAFEPack",
        "ConcatCell",
        "GlobalPoolingCell",
        "SumCell",
    ):
        setattr(ops, name, type(name, (_UnusedMMCVOp,), {}))
    for name in (
        "deform_conv2d",
        "nms_match",
        "point_sample",
        "rel_roi_point_to_rel_img_point",
        "sigmoid_focal_loss",
    ):
        setattr(ops, name, _unused_function)

    submodules = {
        "carafe": ("CARAFEPack",),
        "merge_cells": ("ConcatCell", "GlobalPoolingCell", "SumCell"),
        "modulated_deform_conv": ("ModulatedDeformConv2d",),
        "multi_scale_deform_attn": ("MultiScaleDeformableAttention",),
        "nms": ("nms", "batched_nms", "nms_match"),
        "roi_align": ("roi_align", "RoIAlign"),
    }
    for module_name, names in submodules.items():
        module = types.ModuleType(f"mmcv.ops.{module_name}")
        for name in names:
            setattr(module, name, getattr(ops, name))
        sys.modules[module.__name__] = module

    sys.modules["mmcv.ops"] = ops
    mmcv.ops = ops

    # TI's train.py imports these MMDeploy helpers even when ONNX export is off.
    # For export, use the real TI package on PYTHONPATH instead.
    export_mode = os.environ.get("ROAD_DAMAGE_EXPORT_MODE", "0").lower() in {
        "1", "true", "yes"
    }
    if export_mode:
        # MMDeploy r11 uses TorchScript ONNX export APIs. PyTorch 2.9 defaults
        # to the newer dynamo exporter, which adds an onnxscript dependency and
        # is not the path exercised by TI's exporter.
        _torch_onnx_export = _torch_onnx.export

        def _torchscript_onnx_export(*args, **kwargs):
            kwargs.setdefault("dynamo", False)
            return _torch_onnx_export(*args, **kwargs)

        _torch_onnx.export = _torchscript_onnx_export

    if not export_mode:
        mmdeploy = types.ModuleType("mmdeploy")
        mmdeploy.__path__ = []
        mmdeploy_utils = types.ModuleType("mmdeploy.utils")
        mmdeploy_utils.save_model_proto = _unused_function
        mmdeploy_utils.build_model_from_cfg = _unused_function
        mmdeploy.utils = mmdeploy_utils
        sys.modules["mmdeploy"] = mmdeploy
        sys.modules["mmdeploy.utils"] = mmdeploy_utils
except Exception as exc:
    # Only print when this opt-in bridge is active; fail early with the cause.
    print(f"TI compatibility bridge failed: {type(exc).__name__}: {exc}")
    raise

