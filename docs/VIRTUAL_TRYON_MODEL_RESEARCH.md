# Virtual try-on model evaluation — 2026-12-20

## Preferred research candidate: Mobile-VTON (CVPR 2026)

Official sources:
- Project: https://zhenchenwan.github.io/Mobile-VTON/
- Code: https://github.com/tmllab/2026_CVPR_Mobile-VTON
- Released checkpoints: https://huggingface.co/FlashStight/Mobile-VTON and https://huggingface.co/AndrewChoyCS/Mobile-VTON
- Paper: https://arxiv.org/abs/2603.00947

Why it is the leading candidate:
- Designed specifically for on-device virtual try-on.
- Paper/project reports a 415M-parameter architecture and full-resolution 1024x768 output.
- Supplementary material reports approximately 80 seconds end-to-end on a mobile NPU under the paper's test setup.
- Inputs are a person image and a garment image, matching the WARDROBE AI fitting-room workflow.

Critical integration constraints:
1. The released official repository is a research PyTorch implementation with a Python environment and inference scripts, not a ready-made Android AAR or drop-in ONNX/TFLite model.
2. A real Android port requires exporting and validating each model component, mapping operations to a supported mobile runtime/NPU delegate, memory planning, quantization validation, and testing on the target device.
3. The checkpoint/code license is CC BY-NC-SA 4.0. It is not suitable for a commercial release without a separate license or permission. Keep it as a research candidate only until product distribution intent and licensing are resolved.
4. The paper's mobile timing is not a guarantee for every Android chipset. Measure on the actual target phone before promising speed or offline compatibility.

## Alternatives reviewed

### DM-VTON
- Official repository: https://github.com/KiseKloset/DM-VTON
- Designed as a distilled/mobile virtual try-on network, with paper results around 37.8 MB model memory and 40 FPS on an NVIDIA Tesla T4.
- The repository license is CC BY-NC-SA 4.0; the implementation is a PyTorch research project and its T4 speed is not an Android performance claim.
- Not selected as the first Android candidate without a proven Android export/runtime path.

### FASHN VTON 1.5
- Documentation: https://github.com/tryonlabs/opentryon/blob/main/docs/docs/local-models/fashn-vton.md
- Described as a 972M-parameter local model, around 2 GB weights, Apache-2.0 for the main code/weights, with third-party component licenses to review.
- More suitable as a local GPU/server fallback than a guaranteed on-device Android model.

## Release decision

Do not claim virtual try-on is implemented until an actual generated result is produced from a user portrait and garment image on the target Android device with network disabled after model installation. Do not silently substitute compositing or an online API for local AI.
