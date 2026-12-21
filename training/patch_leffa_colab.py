#!/usr/bin/env python3
"""Patch official Leffa demo for a single VITON-HD pipeline and T4 VRAM."""
from pathlib import Path

path = Path("/content/Leffa/app.py")
source = path.read_text(encoding="utf-8")
old = '''        self.densepose_predictor = DensePosePredictor(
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

        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        vt_model_hd = LeffaModel(
'''
new = '''        import torch
        print("[Leffa] Initializing preprocessors on CPU to reserve T4 VRAM...", flush=True)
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
        print("[Leffa] Building VITON-HD pipeline only...", flush=True)
        vt_model_hd = LeffaModel(
'''
if "[Leffa] Initializing preprocessors on CPU" in source:
    print("Leffa app.py is already patched; leaving it unchanged.")
elif source.count(old) == 1:
    source = source.replace(old, new)
else:
    raise SystemExit("Could not identify the expected upstream initialization block; refusing unsafe patch.")
source = source.replace(
    '        self.vt_inference_hd = LeffaInference(model=vt_model_hd)\n',
    '        self.vt_inference_hd = LeffaInference(model=vt_model_hd)\n        print("[Leffa] VITON-HD pipeline loaded.", flush=True)\n',
    1,
)
path.write_text(source, encoding="utf-8")
print("Patched app.py: CPU-only preprocessing models, one VITON-HD diffusion pipeline.")
