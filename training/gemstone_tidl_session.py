#!/usr/bin/env python3
"""Create a Gemstone O1 ONNX Runtime session pinned to the two AI CPU cores.

This is an inference-side scaffold, not a model trainer or TIDL compiler.
Use the TI ONNX Runtime build supplied by the Gemstone SDK. The TIDL provider
will execute supported model subgraphs on C7x/MMA; CPUExecutionProvider is the
fallback for unsupported operators and normal host-side work.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def parse_cpu_ids(raw: str) -> set[int]:
    try:
        cpu_ids = {int(part.strip()) for part in raw.split(",") if part.strip()}
    except ValueError as exc:
        raise argparse.ArgumentTypeError("CPU IDs must be comma-separated integers") from exc
    if len(cpu_ids) != 2:
        raise argparse.ArgumentTypeError("Exactly two CPU IDs must be assigned to the AI process")
    if min(cpu_ids) < 0:
        raise argparse.ArgumentTypeError("CPU IDs cannot be negative")
    return cpu_ids


def pin_process(cpu_ids: set[int]) -> None:
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("CPU affinity requires the Gemstone Linux runtime")
    allowed = os.sched_getaffinity(0)
    unavailable = cpu_ids - allowed
    if unavailable:
        raise RuntimeError(
            f"Requested CPUs {sorted(unavailable)} are unavailable to this process; "
            f"OS currently allows {sorted(allowed)}"
        )
    os.sched_setaffinity(0, cpu_ids)


def create_session(
    model_path: Path,
    artifacts_dir: Path,
    tidl_tools_path: Path,
    cpu_threads: int = 2,
):
    # Pin before importing ONNX Runtime so its CPU thread pools inherit affinity.
    if cpu_threads != 2:
        raise ValueError("This project reserves exactly two CPU cores for the AI process")
    os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_threads)

    import onnxruntime as ort

    available_providers = ort.get_available_providers()
    if "TIDLExecutionProvider" not in available_providers:
        raise RuntimeError(
            "TIDLExecutionProvider is missing. Use the ONNX Runtime package from "
            "the Gemstone O1 SDK, not the generic pip onnxruntime package."
        )
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    if not artifacts_dir.is_dir():
        raise FileNotFoundError(f"TIDL artifacts directory not found: {artifacts_dir}")
    if not tidl_tools_path.is_dir():
        raise FileNotFoundError(f"TIDL tools directory not found: {tidl_tools_path}")

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = cpu_threads
    session_options.inter_op_num_threads = 1
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    tidl_options = {
        "artifacts_folder": str(artifacts_dir.resolve()),
        "tidl_tools_path": str(tidl_tools_path.resolve()),
    }
    session = ort.InferenceSession(
        str(model_path.resolve()),
        sess_options=session_options,
        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
        provider_options=[tidl_options, {}],
    )
    print(f"Process CPU affinity: {sorted(os.sched_getaffinity(0))}")
    print(f"ONNX Runtime providers: {session.get_providers()}")
    print("ORT CPU threads: intra=2, inter=1; execution=sequential")
    print("Model input(s):", [(item.name, item.shape, item.type) for item in session.get_inputs()])
    print("Model output(s):", [(item.name, item.shape, item.type) for item in session.get_outputs()])
    return session


def run_model(session, input_name: str, input_tensor):
    """Run one already-preprocessed frame tensor and return raw model outputs."""
    return session.run(None, {input_name: input_tensor})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="TI-compiled ONNX model")
    parser.add_argument("--artifacts", type=Path, required=True, help="TIDL artifacts directory")
    parser.add_argument("--tidl-tools", type=Path, required=True, help="SDK 11.0 TIDL tools directory")
    parser.add_argument(
        "--cpu-ids",
        default=os.environ.get("AI_CPU_IDS", "2,3"),
        help="Exactly two Linux CPU IDs; default 2,3 assumes ArduPilot is pinned to 0,1",
    )
    args = parser.parse_args()

    cpu_ids = parse_cpu_ids(args.cpu_ids)
    pin_process(cpu_ids)
    create_session(args.model, args.artifacts, args.tidl_tools)


if __name__ == "__main__":
    main()
