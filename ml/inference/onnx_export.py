"""Optional: export a Table Transformer checkpoint to ONNX and check it against PyTorch.

ONNX is opt-in (``pip install -e backend[onnx]``). The default pipeline never needs it.

    PYTHONPATH=. python -m ml.inference.onnx_export --model microsoft/table-transformer-detection \
        --out data/onnx/tatr-detection.onnx --size 640

The exported graph takes ``pixel_values`` of shape (1, 3, H, W) with dynamic H and W and returns
``logits`` and ``pred_boxes``. ``pixel_mask`` is omitted (single unpadded image), which is exactly how
the pipeline calls the model.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np


def export(model_id: str, out: Path, size: int = 640, opset: int = 17) -> dict:
    import torch
    from transformers import TableTransformerForObjectDetection

    from ml.models.tatr import pinned_revision

    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            o = self.m(pixel_values=pixel_values)
            return o.logits, o.pred_boxes

    model = TableTransformerForObjectDetection.from_pretrained(
        model_id,
        revision=pinned_revision(model_id),  # type: ignore[arg-type]
    ).eval()
    wrapped = Wrapper(model).eval()
    x = torch.randn(1, 3, size, size)
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            wrapped, (x,), str(out), input_names=["pixel_values"], output_names=["logits", "pred_boxes"],
            dynamic_axes={"pixel_values": {2: "height", 3: "width"}}, opset_version=opset, dynamo=False,
        )  # fmt: skip
    return verify(wrapped, out, size)


def verify(wrapped, path: Path, size: int, atol: float = 1e-3) -> dict:
    """Compare ONNX Runtime with PyTorch on a random input of a *different* size than the export trace."""
    import onnxruntime as ort
    import torch

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 3, size + 32, size - 64)).astype(np.float32)
    with torch.inference_mode():
        ref_logits, ref_boxes = (t.numpy() for t in wrapped(torch.from_numpy(x)))
    t0 = time.perf_counter()
    logits, boxes = sess.run(None, {"pixel_values": x})
    dt = time.perf_counter() - t0
    d_logits, d_boxes = (
        float(np.abs(logits - ref_logits).max()),
        float(np.abs(boxes - ref_boxes).max()),
    )
    if d_logits > atol or d_boxes > atol:
        raise RuntimeError(
            f"ONNX output differs from PyTorch: logits {d_logits:.2e}, boxes {d_boxes:.2e} > {atol}"
        )
    return {"path": str(path), "size_mb": round(path.stat().st_size / 2**20, 1), "max_abs_diff_logits": d_logits,
            "max_abs_diff_boxes": d_boxes, "onnx_seconds": round(dt, 3)}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", default="microsoft/table-transformer-detection")
    ap.add_argument("--out", type=Path, default=Path("data/onnx/tatr-detection.onnx"))
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args(argv)
    print(export(a.model, a.out, a.size, a.opset))


if __name__ == "__main__":
    main()
