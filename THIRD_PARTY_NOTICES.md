# Third-party notices

## Fashion clothing segmentation model — YOLO26s-seg

- Model repository: https://huggingface.co/HasanKabir23/Yolov26s-DeepFashion2
- Model file used by the Android build: `best.onnx`, pinned by SHA-256 in `.github/workflows/build-android.yml`.
- Model card declares: Apache License 2.0.
- Model author: Hasan Kabir.
- Training dataset stated by the model card: DeepFashion2.
- Model card reports 13 clothing categories and instance-segmentation outputs.
- Attribution requested by the author: Hasan Kabir, “Fashion Segmentation — YOLO26s-seg” (2026), Hugging Face model repository.
- Model card and license must be rechecked against the exact pinned revision before any commercial distribution. The upstream model card's stated license is not an independent legal audit of the training dataset or every upstream dependency.

## ONNX Runtime for Android

- Project: https://github.com/microsoft/onnxruntime
- Android Maven package: `com.microsoft.onnxruntime:onnxruntime-android:1.22.0`.
- License: MIT (verify the package's bundled license notices for the exact release).

## VTON research code in this repository

The in-repository VTON v2 files are an experimental architecture and training scaffold. They do not include trained production weights and are not represented as a working virtual try-on model.

## Explicitly not bundled

- FASHN VTON weights and inference runtime.
- FASHN Human Parser or its weights.
- Mobile-VTON weights.
- Leffa weights or preprocessing models.
- Any hosted inference API or remote GPU service.

No third-party generative virtual try-on model is currently packaged in the Android application. The installed model performs clothing detection/segmentation only.
