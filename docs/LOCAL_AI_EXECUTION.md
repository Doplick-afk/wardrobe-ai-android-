# WARDROBE AI — Local AI execution plan

This file is the engineering contract for the two core AI capabilities. The app must never display a generated try-on until a real local model has produced an image.

## 1. Local fashion recognition

Runtime: Android native plugin + ONNX Runtime. No photo upload and no inference API.

Current baseline: 13-class YOLO26s-seg ONNX. It is an integration baseline, not a finished WARDROBE AI model. The current decoder is provisional: it reads only the first output tensor, returns at most one best box per class, and does not decode segmentation masks. Do not use its output as a production-quality inventory without device evaluation.

Required engineering gates:
- inspect all ONNX input/output tensor names, shapes, and types from the actual pinned model;
- use aspect-preserving letterbox preprocessing and invert the transform for boxes/masks;
- decode every detection, apply confidence filtering and class-aware NMS;
- decode segmentation prototype/coefficient outputs into full-resolution masks;
- map labels to wardrobe categories and infer attributes separately from category;
- evaluate precision, recall, mAP50-95 and mask quality on a held-out, license-reviewed set;
- test offline on physical Android hardware, measuring latency, memory and thermal behavior.

## 2. Virtual try-on

The try-on engine is a separate image-generation model. It receives:
- a user portrait/full-body photo;
- one selected garment photo from the local wardrobe;
- garment category (upper body, lower body, dress, outerwear);
- optional body/pose parsing and garment/person masks.

It must return a newly generated image, stored locally. Keep original photo and garment image unchanged. Never silently substitute a collage, overlay, or fabricated preview for a generated result.

### Research candidate — not approved for commercial embedding

Mobile-VTON (CVPR 2026) is the closest research direction found for true offline mobile try-on. Its paper reports 415M parameters and on-device inference, but the official repository and checkpoints declare CC BY-NC-SA 4.0. This is non-commercial licensing; do not bundle, redistribute, fine-tune, or ship its code/weights in a commercial WARDROBE AI build without separate written permission.

CatVTON and IDM-VTON also declare CC BY-NC-SA 4.0. They are useful research baselines, not approved production dependencies.

### Commercially promising research candidate — FASHN VTON v1.5

FASHN VTON v1.5 is the strongest candidate for the first real try-on engine: its code and core try-on weights declare Apache-2.0, it accepts a person photo plus a flat-lay or model-worn garment photo, and the model card reports roughly 8 GB GPU memory for inference. The published model is approximately 972M parameters / about 2 GB of weights and generates 576×864 images.

Important dependency exception: the official pipeline also loads FASHN Human Parser. Its own license points to NVIDIA's SegFormer license, which restricts the parser and derivatives to non-commercial research/evaluation. Therefore the full out-of-box pipeline is NOT cleared for a commercial product. Before integration, either obtain written commercial permission for that parser or replace it with a separately licensed, independently validated human/clothing parser. DWPose and YOLOX are listed as Apache-2.0 components.

FASHN VTON is a GPU/PyTorch pipeline, not an Android-ready ONNX/TFLite package. It is not approved as the Android runtime. The product requirement is strict on-device inference: no cloud API, no remote server, and no photo upload. FASHN may only be retained if a legally compliant conversion can run within target Android memory, thermal and latency limits; otherwise choose a smaller commercial-license-compatible mobile model.

### Deployment constraints

- A full diffusion try-on model is materially larger and more compute-intensive than garment classification.
- The model must be converted/optimized for a supported mobile runtime and verified on target Android devices; a Python/CUDA demo is not proof of Android compatibility.
- Model weights must have a verified redistribution/commercial license, pinned source revision and SHA-256 checksum.
- All parser, pose, preprocessing and base-model dependencies must be license-reviewed individually.
- If a genuinely on-device model cannot meet quality and performance gates, keep the try-on unavailable rather than sending private photos to a cloud service or pretending it is offline.
- The UI must contain no remote endpoint, API key, cloud-consent checkbox, or fetch call for virtual try-on.
- Android `WardrobeTryOn` capability gate reports whether a verified local model package is present. It deliberately reports `ready=false` until a real runtime and model pass physical-device tests.

## 3. Model release contract

A model can be enabled in the app only when all are present:
1. model file(s) and a manifest containing version, source, license, checksum, input/output contract and runtime;
2. reproducible preprocessing and postprocessing;
3. automated shape/checksum/runtime smoke tests;
4. evaluation report with test-set provenance and per-category metrics;
5. successful offline test on a physical Android device.

## Current status (2026-12-20)

- Fashion recognition: ONNX baseline is bundled in the Android build; inference code exists but needs decoder, segmentation, preprocessing and device validation.
- Virtual try-on: not installed. No generated result is currently produced.
- Remote try-on API settings and network request have been removed from the fitting-room UI.
- Native Android offline capability gate is registered; it reports model-not-installed until a verified mobile model package is shipped.
- No WARDROBE AI-specific recognition or try-on weights have been trained yet.
