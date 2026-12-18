# -*- coding: utf-8 -*-
"""Recreate the browser demo's int8 ONNX models.

The unquantized models come from ONNX Model Zoo:
    demo/models/{candy,mosaic,udnie,rain-princess}-9.onnx

Dynamic quantization turns the Conv weights into 8-bit integers and keeps
the activations dynamically quantized (DynamicQuantizeLinear / ConvInteger).
This is the shape of the checked-in demo/models_q/*.q.onnx files.

    python -m pip install onnxruntime onnx
    python quantize_demo_models.py

This script is optional: the page ships with the quantized models, and the
experiment scripts do not need onnxruntime.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "demo" / "models"
DST = ROOT / "demo" / "models_q"
MODELS = ("candy-9", "mosaic-9", "udnie-9", "rain-princess-9")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true", help="re-quantize existing files")
    args = parser.parse_args()
    DST.mkdir(parents=True, exist_ok=True)

    for name in MODELS:
        source = SRC / f"{name}.onnx"
        target = DST / f"{name}.q.onnx"
        if not source.exists():
            raise SystemExit(f"missing {source}")
        if target.exists() and not args.overwrite:
            print(f"skip {target.relative_to(ROOT)} (exists; use --overwrite)")
            continue
        quantize_dynamic(
            model_input=str(source),
            model_output=str(target),
            op_types_to_quantize=["Conv"],
            weight_type=QuantType.QUInt8,
        )
        print(
            f"{target.relative_to(ROOT)}: "
            f"{source.stat().st_size / 1024 / 1024:.1f} MB -> "
            f"{target.stat().st_size / 1024 / 1024:.1f} MB"
        )


if __name__ == "__main__":
    main()
