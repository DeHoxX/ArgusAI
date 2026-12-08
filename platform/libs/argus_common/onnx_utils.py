"""Shared CPU-tuned ONNX Runtime session factory."""

from __future__ import annotations

from pathlib import Path

import onnxruntime as ort


def recommended_intra_threads() -> int:
    """Return 0 so ONNX Runtime auto-selects physical cores without SMT oversubscription."""
    return 0


def create_cpu_session(model_path: str | Path, *, intra_threads: int | None = None) -> ort.InferenceSession:
    """Create a graph-optimized sequential CPU ExecutionProvider InferenceSession."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads if intra_threads is not None else recommended_intra_threads()
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
