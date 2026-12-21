#!/usr/bin/env python3
"""Idempotently reduce the official Leffa demo to its VITON-HD path."""
from pathlib import Path

path = Path("/content/Leffa/app.py")
source = path.read_text(encoding="utf-8")

# Replace the complete preprocessor setup. Accept either upstream or our own
# patched form so rerunning this cell is safe.
start = source.find("        self.mask_predictor = AutoMasker(")
end_marker = "        self.openpose = OpenPose(\n            body_model_path=\"./ckpts/openpose/body_pose_model.pth\",\n        )"
end = source.find(end_marker, start)
if start >= 0 and end >= 0:
    end += len(end_marker)
    replacement = '''        # AutoMasker is unused by this VITON-HD inference path.
        import torch
        print("[Leffa] Initializing DensePose/OpenPose/Parsing...", flush=True)
        _cuda_available = torch.cuda.is_available
        torch.cuda.is_available = lambda: False
        try:
            self.densepose_predictor = DensePosePredictor(
                config_path="./ckpts/densepose/densepose_rcnn_R_50_FPN_s1x.yaml",
                weights_path="./ckpts/densepose/model_final_162be9.pkl",
            )
            self.parsing = Parsing(
                atr_path="./ckpts/humanparsing/parsing_atr.onnx",
                lip_path="./ckpts/humanparsing/parsing_lip.onnx",
            )
            self.openpose = OpenPose(
                body_model_path="./ckpts/openpose/body_pose_model.pth",
            )
        finally:
            torch.cuda.is_available = _cuda_available
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("[Leffa] GPU free GiB:", round(torch.cuda.mem_get_info()[0] / 1024**3, 2), flush=True)
        print("[Leffa] Building VITON-HD pipeline only...", flush=True)'''
    source = source[:start] + replacement + source[end:]
elif "[Leffa] Initializing DensePose/OpenPose/Parsing..." not in source:
    raise SystemExit("Cannot identify either upstream or patched preprocessor block; app.py left unchanged.")

# Remove optional model weight loading; callbacks remain dormant unless clicked.
for block_start, block_end in [
    ("        vt_model_dc = LeffaModel(", "        self.vt_inference_dc = LeffaInference(model=vt_model_dc)"),
    ("        pt_model = LeffaModel(", "        self.pt_inference = LeffaInference(model=pt_model)"),
]:
    a = source.find(block_start)
    if a >= 0:
        b = source.find(block_end, a)
        if b < 0:
            raise SystemExit("Cannot locate optional pipeline end marker; app.py left unchanged.")
        b += len(block_end)
        source = source[:a] + source[b:]

marker = "        self.vt_inference_hd = LeffaInference(model=vt_model_hd)"
if marker not in source:
    raise SystemExit("VITON-HD initialization marker not found; app.py left unchanged.")
if "[Leffa] VITON-HD pipeline loaded." not in source:
    source = source.replace(marker, marker + '\\n        print("[Leffa] VITON-HD pipeline loaded.", flush=True)', 1)

# Do not offer the removed DressCode model in the UI.
source = source.replace(
    'choices=[("VITON-HD (Recommended)", "viton_hd"),\n                                     ("DressCode (Experimental)", "dress_code")],',
    'choices=[("VITON-HD", "viton_hd")],',
)
path.write_text(source, encoding="utf-8")
compile(source, str(path), "exec")
print("Leffa app.py patched and syntax-checked: VITON-HD only.")
