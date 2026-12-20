#!/usr/bin/env python3
"""Run the packaged fashion ONNX model on a deterministic synthetic input."""
import json
import sys
import numpy as np
import onnxruntime as ort

path = sys.argv[1]
session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
inputs = session.get_inputs()
if len(inputs) != 1:
    raise SystemExit(f"Expected one image input, got {len(inputs)}")
image_input = inputs[0]
shape = image_input.shape
if len(shape) != 4 or shape[0] not in (1, "batch", None):
    raise SystemExit(f"Unsupported input tensor shape: {shape}")
height = int(shape[2]) if isinstance(shape[2], int) and shape[2] > 0 else 416
width = int(shape[3]) if isinstance(shape[3], int) and shape[3] > 0 else 416
dtype = np.float32 if image_input.type == "tensor(float)" else None
if dtype is None:
    raise SystemExit(f"Unsupported input type: {image_input.type}")
sample = np.zeros((1, 3, height, width), dtype=dtype)
outputs = session.run(None, {image_input.name: sample})
if not outputs:
    raise SystemExit("Model returned no outputs")
summary = []
for meta, value in zip(session.get_outputs(), outputs):
    arr = np.asarray(value)
    if not np.isfinite(arr).all():
        raise SystemExit(f"Output {meta.name} contains NaN or infinity")
    summary.append({"name": meta.name, "shape": list(arr.shape), "dtype": str(arr.dtype),
                    "min": float(arr.min()) if arr.size else None,
                    "max": float(arr.max()) if arr.size else None})
print(json.dumps({"input": {"name": image_input.name, "shape": [1,3,height,width],
                            "declared_shape": shape, "type": image_input.type},
                  "metadata": session.get_modelmeta().custom_metadata_map,
                  "outputs": summary}, indent=2))
