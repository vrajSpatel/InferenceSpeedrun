import argparse
import warnings
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from app.backends import OnnxBackend, TorchBackend
from app.config import INT8_MODEL, ONNX, ONNX_MODEL

EXAMPLES = ["a great film", "a dull and boring mess of a film"]
CHECKS = ["i loved every minute", "terrible", "not nearly as funny as it thinks it is"]


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export(path: Path):
    backend = TorchBackend()
    inputs = backend.tokenize(EXAMPLES)
    example = (inputs["input_ids"], inputs["attention_mask"])
    shape = {0: torch.export.Dim("batch"), 1: torch.export.Dim("tokens", max=512)}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        Logits(backend.model),
        example,
        path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_shapes={"input_ids": shape, "attention_mask": shape},
        dynamo=True,
        external_data=False,
    )

    expected = backend.run(backend.tokenize(CHECKS))
    exported = OnnxBackend(ONNX)
    actual = exported.run(exported.tokenize(CHECKS))
    np.testing.assert_allclose(actual, expected, atol=1e-3)


def quantize(source: Path, path: Path):
    prepared = path.with_suffix(".prepared.onnx")
    quant_pre_process(source, prepared, skip_symbolic_shape=True)
    quantize_dynamic(
        prepared,
        path,
        weight_type=QuantType.QInt8,
        reduce_range=True,
        per_channel=True,
    )
    prepared.unlink()


def main():
    parser = argparse.ArgumentParser(description="Export the model to ONNX and INT8")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    if args.force or not ONNX_MODEL.exists():
        export(ONNX_MODEL)
    if args.force or not INT8_MODEL.exists():
        quantize(ONNX_MODEL, INT8_MODEL)
    for path in (ONNX_MODEL, INT8_MODEL):
        print(f"{path}: {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
