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

- Mobile-VTON (CVPR 2026) is explicitly designed for offline mobile use and reports a 415M-parameter model, but its official repository places code and checkpoints under CC BY-NC-SA 4.0. It is not cleared for commercial deployment without separate permission.
- FASHN VTON v1.5 publishes Apache-2.0 code and weights and supports local inference, but its documented weights total about 2 GB and the pipeline is built around a desktop/PyTorch runtime. The human-parser component has separate terms. It is a possible quality reference, not yet an Android-ready implementation.
- DM-VTON reports speed on an NVIDIA T4; this is not evidence of speed or compatibility on an Android phone, and its complete model/data license chain still needs review.

No candidate is approved solely from a paper, model-card claim, successful ONNX load, or desktop benchmark.
