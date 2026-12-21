#!/usr/bin/env python3
"""Robustly reduce the official Leffa demo initialization to its VITON-HD path."""
from pathlib import Path

path = Path("/content/Leffa/app.py")
if not path.is_file():
    raise SystemExit(f"Leffa app.py not found: {path}")
source = path.read_text(encoding="utf-8")

# Accept JPG/WebP uploads even when optional garment preprocessing is enabled.
# The upstream helper currently insists on a .png filename although Pillow
# can decode the other formats. Convert to a temporary RGBA PNG transparently.
old_png_guard = '''            if isinstance(ref_image_path, str) and ref_image_path.lower().endswith('.png'):
                # preprocess_garment_image returns a 768x1024 image.
                ref_image = preprocess_garment_image(ref_image_path)
            else:
                raise ValueError("Reference garment image must be a PNG file when preprocessing is enabled.")'''
new_png_guard = '''            import tempfile
            from pathlib import Path
            if not ref_image_path:
                raise ValueError("Please upload a garment image first.")
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                garment_png = Path(tmp.name)
            try:
                Image.open(ref_image_path).convert("RGBA").save(garment_png, format="PNG")
                # preprocess_garment_image returns a 768x1024 image.
                ref_image = preprocess_garment_image(str(garment_png))
            finally:
                garment_png.unlink(missing_ok=True)'''
if old_png_guard in source:
    source = source.replace(old_png_guard, new_png_guard, 1)
elif "garment_png = Path(tmp.name)" not in source:
    raise SystemExit("Cannot locate garment PNG validation block; app.py left unchanged.")

# Delete unused checkpoints left by earlier full-repository downloads.
import shutil
ckpts = path.parent / 'ckpts'
for name in ('pose_transfer.pth', 'virtual_tryon_dc.pth'):
    target = ckpts / name
    if target.is_file():
        target.unlink()
for name in ('stable-diffusion-xl-1.0-inpainting-0.1', 'schp'):
    target = ckpts / name
    if target.is_dir():
        shutil.rmtree(target)

# Instrument import-time startup: the previous run died before any existing
# stage message, which means Python may be killed while importing dependencies.
# AutoMasker is unused in the VITON-HD-only path and pulls extra dependencies.
source = source.replace(
    "from leffa_utils.garment_agnostic_mask_predictor import AutoMasker\n",
    "",
)
import_markers = [
    ("import numpy as np", "[Leffa stage] importing numpy"),
    ("from PIL import Image", "[Leffa stage] importing Pillow"),
    ("from huggingface_hub import snapshot_download", "[Leffa stage] importing Hugging Face Hub"),
    ("from leffa.transform import LeffaTransform", "[Leffa stage] importing Leffa transform"),
    ("from leffa.model import LeffaModel", "[Leffa stage] importing Leffa model"),
    ("from leffa.inference import LeffaInference", "[Leffa stage] importing Leffa inference"),
    ("from leffa_utils.densepose_predictor import DensePosePredictor", "[Leffa stage] importing DensePose"),
    ("from leffa_utils.utils import resize_and_center", "[Leffa stage] importing Leffa utilities"),
    ("from preprocess.humanparsing.run_parsing import Parsing", "[Leffa stage] importing human parsing"),
    ("from preprocess.openpose.run_openpose import OpenPose", "[Leffa stage] importing OpenPose"),
    ("import gradio as gr", "[Leffa stage] importing Gradio"),
]
for statement, message in import_markers:
    if statement in source and message not in source:
        source = source.replace(statement, f'print("{message}", flush=True)\n{statement}', 1)

# Reduce the model-loading peak: upstream constructs both UNets and the VAE
# in FP32, then loads a multi-GB checkpoint into them before casting to FP16.
# Cast the initialized modules first and memory-map the checkpoint so tensors
# are streamed from disk instead of eagerly duplicated in host RAM.
model_path = path.parent / "leffa" / "model.py"
model_source = model_path.read_text(encoding="utf-8")
old_load = '''        if pretrained_model != "" and pretrained_model is not None:
            self.load_state_dict(torch.load(
                pretrained_model, map_location="cpu"))
            logger.info(
                "Load pretrained model from {}".format(pretrained_model))'''
new_load = '''        if pretrained_model != "" and pretrained_model is not None:
            print("[Leffa] Converting initialized model to FP16 before checkpoint load...", flush=True)
            self.half()
            print("[Leffa] Memory-mapped checkpoint load starting...", flush=True)
            try:
                checkpoint = torch.load(
                    pretrained_model,
                    map_location="cpu",
                    mmap=True,
                    weights_only=True,
                )
            except (TypeError, RuntimeError) as exc:
                # Compatibility fallback when mmap/weights_only is unsupported.
                print(f"[Leffa] mmap loading unavailable ({type(exc).__name__}); using standard CPU load.", flush=True)
                checkpoint = torch.load(pretrained_model, map_location="cpu")
            self.load_state_dict(checkpoint)
            del checkpoint
            logger.info(
                "Load pretrained model from {}".format(pretrained_model))
            print("[Leffa] Checkpoint loaded into FP16 model.", flush=True)'''
if old_load in model_source:
    model_source = model_source.replace(old_load, new_load, 1)
elif "[Leffa] Memory-mapped checkpoint load starting..." not in model_source:
    raise SystemExit("Cannot locate LeffaModel checkpoint-loading block; model.py left unchanged.")
compile(model_source, str(model_path), "exec")
model_path.write_text(model_source, encoding="utf-8")
print("Leffa model loader patched: FP16 before mmap checkpoint load.")

# The upstream app downloads the entire 36.8 GB repository by default,
# including two unused multi-GB checkpoints. Restrict it to VITON-HD assets.
download_call = 'snapshot_download(repo_id="franciszzj/Leffa", local_dir="./ckpts")'
download_replacement = '''print("[Leffa] Checkpoint download starting (VITON-HD assets only)...", flush=True)
snapshot_download(
    repo_id="franciszzj/Leffa",
    local_dir="./ckpts",
    allow_patterns=[
        "virtual_tryon.pth",
        "stable-diffusion-inpainting/**",
        "densepose/**",
        "humanparsing/**",
        "openpose/**",
        "examples/**",
    ],
)
print("[Leffa] Checkpoint download complete.", flush=True)'''
if download_call in source:
    source = source.replace(download_call, download_replacement, 1)
elif "allow_patterns=[" in source and "[Leffa] Checkpoint download starting" not in source:
    # Upgrade the previously patched download call in an existing Colab checkout.
    a = source.find("snapshot_download(")
    b = source.find("\n)", a)
    if a < 0 or b < 0:
        raise SystemExit("Cannot locate existing restricted snapshot_download block.")
    b += 2
    source = source[:a] + download_replacement + source[b:]
elif "[Leffa] Checkpoint download starting" not in source:
    raise SystemExit("Cannot find checkpoint download call; app.py left unchanged.")


# Replace the entire predictor initialization preamble rather than matching
# fragile implementation-specific AutoMasker/OpenPose snippets.
init_marker = "    def __init__(self):"
model_marker = "        vt_model_hd = LeffaModel("
init_pos = source.find(init_marker)
model_pos = source.find(model_marker, init_pos + len(init_marker)) if init_pos >= 0 else -1
if init_pos < 0 or model_pos < 0:
    raise SystemExit(
        "Cannot locate LeffaPredictor.__init__ and VITON-HD model boundary. "
        f"init_marker={init_pos}, viton_marker={model_pos}. app.py left unchanged."
    )

replacement = '''    def __init__(self):
        # AutoMasker is not used by this inference path. Keep the required
        # DensePose, Parsing and OpenPose preprocessors on CPU.
        import torch
        print("[Leffa] Initializing preprocessors on CPU...", flush=True)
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
        print("[Leffa] Building VITON-HD pipeline...", flush=True)
'''
source = source[:init_pos] + replacement + source[model_pos:]

# Remove the optional DressCode and pose-transfer weight initialization.
for block_start, block_end in [
    ("        vt_model_dc = LeffaModel(", "        self.vt_inference_dc = LeffaInference(model=vt_model_dc)"),
    ("        pt_model = LeffaModel(", "        self.pt_inference = LeffaInference(model=pt_model)"),
]:
    a = source.find(block_start)
    if a >= 0:
        b = source.find(block_end, a)
        if b < 0:
            raise SystemExit(
                f"Found optional model start but not its end marker: {block_start!r}. "
                "app.py left unchanged."
            )
        b += len(block_end)
        source = source[:a] + source[b:]

hd_marker = "        self.vt_inference_hd = LeffaInference(model=vt_model_hd)"
if hd_marker not in source:
    raise SystemExit("VITON-HD inference marker missing after patch; app.py left unchanged.")
if "[Leffa] VITON-HD pipeline loaded." not in source:
    source = source.replace(
        hd_marker,
        hd_marker + '\n        print("[Leffa] VITON-HD pipeline loaded.", flush=True)',
        1,
    )

# Hide the unsupported DressCode choice in the UI.
source = source.replace(
    'choices=[("VITON-HD (Recommended)", "viton_hd"),\n                                     ("DressCode (Experimental)", "dress_code")],',
    'choices=[("VITON-HD", "viton_hd")],',
)

compile(source, str(path), "exec")
path.write_text(source, encoding="utf-8")
print("Leffa app.py patched and syntax-checked: VITON-HD initialization only.")
