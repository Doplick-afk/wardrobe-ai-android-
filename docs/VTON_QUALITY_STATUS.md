# VTON quality status (2026-12-22)

## Current decision: NOT READY

The Android application can be compiled, but the virtual try-on generator is not accepted for user testing or release.

### Evidence

- CI workflow run: https://github.com/Doplick-afk/wardrobe-ai-android-/actions/runs/50916870750
- The real-photo test executed ONNX inference on 8 examples from the official VITON-HD test split.
- Visual inspection of the generated montages showed large blurred/color-block regions in place of transferred garments. Tensor-shape and finite-value checks passed, but those checks do not establish perceptual quality.
- The current `training/wardrobe_tryon_model_v3.py` explicitly defines an original architecture without trained weights. A structurally valid ONNX export from randomly initialized parameters is not a usable try-on model.
- The VITON-HD test data is marked CC BY-NC 4.0 in the test report and must not be treated as cleared commercial training data.

### Important separation of capabilities

- Android build success proves that the app package compiles.
- The Android fashion-segmentation ONNX model detects/segments clothing; it does not generate a person wearing a new garment.
- The VTON generation path remains experimental and must report `ready=false` until a trained model passes visual quality checks.

### Release gate

Do not mark VTON ready until all of the following are true:

1. The exact model checkpoint and every dependency have a documented license suitable for the intended commercial use.
2. The checkpoint is demonstrably trained (not random initialization) and its provenance is recorded.
3. Inference is integrated into the Android app without network access.
4. A fixed, rights-cleared validation set is used; results are reviewed as images, not just tensor shapes.
5. The test set covers tops, bottoms and one-piece garments, multiple body poses, varied skin tones and garment colors.
6. Outputs preserve face, hair, hands, body boundaries and background; garment shape, print and color are recognizable; no large blur blocks, seams, holes or obvious body distortions.
7. Inference time, peak memory and thermal behavior are measured on a real target Android device.
8. The app only reports ready after the quality gate passes.

### Candidate research notes

#### Mobile-VTON (CVPR 2026)

- The paper/project page explicitly targets fully offline mobile inference and reports 415M parameters with 1024x768 output.
- The official repository's code and checkpoints are CC BY-NC-SA 4.0. This is not cleared for commercial deployment without separate permission.
- Important implementation gap: the public inference shell uses Accelerate with four processes, batch size 16, 28 denoising steps and bf16 at 1024x768. That is a research evaluation recipe, not a ready-to-integrate Android application. A dedicated mobile runtime, memory profile and target-device benchmark would still be needed.
- Decision: valuable architecture/quality reference; reject for our commercial build unless licensing is separately resolved.

#### FASHN VTON v1.5

- The model card declares Apache-2.0 for the model; the repository also publishes Apache-2.0 code.
- It is a 972M-parameter MMDiT, with about 2 GB try-on weights plus DWPose ONNX assets; the human-parser component has separate terms that must be cleared.
- The published model card reports around 8 GB VRAM and about 5 seconds on an NVIDIA H100. These figures do not demonstrate feasibility on a phone.
- Decision: strongest currently identified commercially permissive quality baseline, but not a direct Android candidate. Investigate distillation, low-rank/structured compression, reduced resolution and mobile NPU execution only if the resulting derivative model remains within license terms and quality remains acceptable.

#### DM-VTON

- The project README reports 40 FPS on one NVIDIA Tesla T4 and a 37 MB model/memory figure. This is a desktop-GPU result, not an Android benchmark.
- The complete model, pretrained checkpoint and training-data license chain still needs verification before any commercial use.
- Decision: investigate as a lightweight architecture reference, not as an already proven Android solution.

### Current technical direction

Do not continue training the randomly initialized custom VTON v3. Instead:
1. Keep Android clothing detection/segmentation as a separate capability from try-on generation.
2. Evaluate trained checkpoints first on real image pairs and inspect full-resolution outputs.
3. Prefer a genuinely small student model or distilled generator over attempting to squeeze a 1B-parameter diffusion model directly onto a phone.
4. Prototype Android inference with ONNX Runtime / NNAPI or an appropriate vendor NPU backend only after selecting a compatible architecture.
5. Measure peak RAM, latency, thermal throttling and battery cost on the actual target device; emulator success is not a substitute.

No candidate is approved solely from a paper, model-card claim, successful ONNX load, or desktop benchmark.
