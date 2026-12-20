# WARDROBE AI VTON v3

VTON v3 is an experimental, locally trained virtual try-on baseline for offline Android inference.

## Design

- Inputs: a clothing-agnostic person image, a garment image, and a binary garment-region mask.
- A dual encoder learns person/garment feature matching and predicts a dense sampling flow.
- A synthesis U-Net refines the warped garment using person, mask, and visibility features.
- The final output is composited through the garment mask. Pixels outside the mask are copied from the input person exactly.
- The model does not detect or create its own person-agnostic input or garment mask.

## Training and exported artifact

The first Colab run completed 25 epochs on a Tesla T4. The user-provided export was 4,993,911 bytes and Colab printed both `Exported` and `ONNX validated`. Checkpoint and ONNX files were saved under Google Drive's `WARDROBE_AI_VTON_V3` folder. This confirms graph export/structural validation in Colab, not output quality or Android runtime parity.

The dataset is Glance VTON Synthetic Pairs, declared CC BY 4.0 by its dataset card; preserve attribution in THIRD_PARTY_NOTICES.md.

## Android runtime integration

The Android Gradle patch adds `com.microsoft.onnxruntime:onnxruntime-android:1.22.0` and sets minSdk 24. `WardrobeTryOnPlugin.getStatus()` now attempts to load the packaged graph from:

    android/app/src/main/assets/vton/wardrobe-tryon-v3.onnx

It copies the asset to app-private storage and opens it with ONNX Runtime, returning model/runtime status and graph input/output names. The model binary is not yet committed or packaged. Put the exported file at the path above before building the APK.

The graph inputs are `person_agnostic`, `garment`, and `garment_mask`; output is `tryon_image`. The export is fixed-size 256x256 in the current training run. Image tensors are RGB float32 NCHW normalized to [-1, 1]; mask is float32 NCHW in [0, 1].

## Remaining work before real try-on

1. Package the exact exported ONNX file in Android assets.
2. Run Android ONNX Runtime session creation and compare output against the Colab/PyTorch output.
3. Implement on-device person parsing / garment-region mask generation and the clothing-agnostic person preprocessing. These are mandatory inputs, not optional polish.
4. Implement image/tensor preprocessing and postprocessing with correct RGB, resize, normalization, and mask polarity.
5. Benchmark memory, latency, and visual quality on physical Android devices using real photos and varied garments.
6. Only then enable the try-on UI and report the feature as ready.

## Honest status

Training and ONNX export were completed in Colab. The Android plugin now has a native ONNX Runtime graph-verification path, but the ONNX binary is not yet packaged in the repository, preprocessing is not implemented, and end-to-end Android inference has not been tested. Therefore WARDROBE AI does not yet have verified working on-device virtual try-on. No overlay fallback or remote inference is used.
