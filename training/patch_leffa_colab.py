#!/usr/bin/env python3
"""Patch official Leffa demo for a single VITON-HD pipeline and reduced T4 VRAM."""
from pathlib import Path

path = Path("/content/Leffa/app.py")
source = path.read_text(encoding="utf-8")

start = source.find("        self.mask_predictor = AutoMasker(")
end_marker = "        self.openpose = OpenPose(\n            body_model_path=\"./ckpts/openpose/body_pose_model.pth\",\n        )"
end = source.find(end_marker, start)
if start < 0 or end < 0:
    if "[Leffa] Initializing preprocessors on CPU" in source:
        print("Leffa app.py is already patched; leaving it unchanged.")
    else:
        raise SystemExit("Could not locate official Leffa preprocessor initialization block.")
else:
    end += len(end_marker)
    replacement = '''        # Skip unused AutoMasker; keep only preprocessors needed for VITON-HD.
        import torch
        print("[Leffa] Initializing DensePose/OpenPose/Parsing on CPU...", flush=True)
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

# Remove DressCode and pose-transfer pipeline initialization; VITON-HD only.
for block_start, block_end in [
    ("        vt_model_dc = LeffaModel(", "        self.vt_inference_dc = LeffaInference(model=vt_model_dc)"),
    ("        pt_model = LeffaModel(", "        self.pt_inference = LeffaInference(model=pt_model)"),
]:
    a = source.find(block_start)
    if a >= 0:
        b = source.find(block_end, a)
        if b < 0:
            raise SystemExit("Could not locate optional pipeline end marker.")
        b += len(block_end)
        source = source[:a] + source[b:]

marker = "        self.vt_inference_hd = LeffaInference(model=vt_model_hd)"
if marker not in source:
    raise SystemExit("VITON-HD initialization marker not found.")
if "[Leffa] VITON-HD pipeline loaded." not in source:
    source = source.replace(marker, marker + '\\n        print("[Leffa] VITON-HD pipeline loaded.", flush=True)', 1)

path.write_text(source, encoding="utf-8")
print("Patched app.py: skipped AutoMasker, CPU preprocessors, VITON-HD pipeline only.")
