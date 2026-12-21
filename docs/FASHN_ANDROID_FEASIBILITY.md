# FASHN VTON 1.5 — Android feasibility assessment

Date: 2026-12-21
Status: GPU evaluation candidate only; not an Android implementation.

## What was verified from the official source

The official repository README documents:
- TryOnPipeline(weights_dir=..., device=...);
- required files: model.safetensors, DWPose yolox_l.onnx, and dw-ll_ucoco_384.onnx;
- human parser weights downloaded on first use;
- garment categories tops, bottoms, one-pieces;
- garment photo modes model and flat-lay;
- 20 / 30 / 50 diffusion steps;
- 576 x 864 model input/output geometry in the model implementation;
- bf16 inference on supported Ampere+ CUDA GPUs, otherwise float32.

The experiment notebook follows that public API and first runs the two official example images before asking for personal photos. This separates package/model setup failures from failures caused by an input photo.

## Why this is not a direct Android conversion

The official TryOnModel is a large MMDiT:
- hidden size 1280;
- 10 attention heads;
- 8 double-stream blocks;
- 16 single-stream blocks;
- 4 patch-mixer blocks;
- patch size 12 at 864 x 576 input geometry;
- PyTorch scaled-dot-product attention, rotary positional embedding, and an iterative Euler sampling loop.

This is not a small feed-forward network that can simply be exported to ONNX and put in the existing Android plugin. A conversion would need a fixed-shape export path, attention/operator support, numerical parity checks, quantization calibration, memory profiling, and runtime benchmarking. The DWPose stage still needs a mobile-compatible runtime. The restricted human parser has been removed from the supported flat-lay / segmentation-free path by the local patch.

The main model's nominal ~2 GB weights are only the storage floor. Runtime memory includes model parameters, activations, attention intermediates, pose/parser networks, and image buffers. Android memory and thermal constraints are materially different from desktop GPU inference.

## Android decision gates

Do not start a production port until all of these are true:
1. Official example inference completes on Colab GPU.
2. At least 10 varied real-photo pairs are generated and visually reviewed.
3. Clothing identity, garment silhouette, body alignment, face/hands preservation and background quality pass.
4. Keep the supported workflow constrained to flat-lay + segmentation-free, and audit the remaining DWPose/model dependencies and their redistribution terms. If model-worn garment photos are later required, a separately licensed parser must be added and validated.
5. The model can be exported or otherwise executed by a supported Android runtime with acceptable numeric parity.
6. Physical-device offline tests pass on the target Android device, with measured peak memory, latency, battery and thermal behavior.

## Current implementation state

- Colab notebook is prepared; it has not been run in the user's Google Colab session.
- No FASHN weights have been installed in the Android app.
- The Colab route now patches out the restricted human parser for flat-lay wardrobe photos; it has not yet been executed.
- No ONNX/TFLite conversion has been claimed.
- The previous v3 model remains experimental and must not be used as a fallback preview.
- Until a verified on-device model passes the gates above, the Android app should report try-on unavailable rather than display a fake result.

## Official source files reviewed

- https://github.com/fashn-AI/fashn-vton-1.5
- https://raw.githubusercontent.com/fashn-AI/fashn-vton-1.5/main/src/fashn_vton/pipeline.py
- https://raw.githubusercontent.com/fashn-AI/fashn-vton-1.5/main/src/fashn_vton/tryon_mmdit.py
- https://github.com/fashn-AI/fashn-human-parser
