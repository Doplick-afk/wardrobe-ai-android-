# WARDROBE AI — Android test build

Private Android wrapper for the WARDROBE AI Dark Luxury web prototype.

## Build
GitHub Actions builds a debug APK on every push to main or manually from Actions → Build WARDROBE AI Android APK. Download the `wardrobe-ai-debug-apk` artifact.

## Current scope
This first Android package wraps the existing responsive web prototype in a Capacitor WebView. Wardrobe metadata is stored locally; clothing and personal photos are stored in IndexedDB on the device. Existing wardrobe photo data is migrated locally. No cloud account or backend is included. The Android package includes a general-purpose on-device image-labeling model for initial garment suggestions; dedicated fashion recognition and virtual try-on generation remain under development. Treat this as a test build, not a production release.

## Mobile interface refresh

The app now uses a dark violet visual system inspired by the approved mobile reference: five primary bottom-navigation destinations, violet active states and actions, rounded wardrobe cards, compact mobile spacing, and a two-column fitting-room layout on standard phone widths. Planner remains reachable from the Profile screen. System browser chrome uses the matching dark theme. The fitting-room UI still reports honestly that local generative try-on is not installed; no synthetic result is shown.

## On-device garment photo analysis

The Android APK build bundles a dedicated 13-class YOLO26s-seg fashion model in ONNX format and uses ONNX Runtime Android for on-device inference. The current model predicts garment categories; the interface also estimates a dominant colour locally. The model's reported metrics have not been independently reproduced, and its detection decoder still requires real-device validation. The web preview does not have access to the Android native model.

Virtual try-on generation is still not implemented: the fitting room stores the portrait and garment selections locally but does not yet synthesize a changed outfit. Do not treat the saved selection screen as a generated try-on.

## Notifications

In-app toast notifications are displayed at the top of the screen, respecting the Android status-bar safe area, with an accessible live announcement.

## WARDROBE AI Fashion Vision

The Android build now bundles a dedicated 13-class YOLO26s-seg ONNX fashion model (Apache-2.0 as declared by its model card) and ONNX Runtime Android. The model weights are fetched during CI and verified against a pinned SHA-256 checksum. Inference is designed to run locally on the phone after installation; photos are not sent to an inference API. The model card reports mAP50 0.55 and 0.43 mAP50-95, but these metrics have not been independently reproduced on our app or the target phone. The current native decoder returns category detections from the model's first output; pixel-level mask decoding and aspect-preserving preprocessing remain engineering work.

Training scripts are in `training/`. They prepare a Fashionpedia subset with explicit CC BY 4.0 image-license filtering and a held-out validation split, then fine-tune the 13-class checkpoint. No new WARDROBE AI checkpoint is claimed until an actual GPU training run and evaluation are completed. A repeatable evaluation/export script is available at `training/evaluate_wardrobe_vision.py`. See `docs/WARDROBE_AI_VISION.md` and `docs/LOCAL_AI_EXECUTION.md` for release gates.

## Local virtual try-on

The app does not yet generate try-on images. The 2026 Mobile-VTON research implementation was evaluated as a candidate, but its code and checkpoints use CC BY-NC-SA 4.0, so they are not approved for a commercial app without separate written permission. No cloud inference is used as a fallback. The try-on engine remains disabled until a model with a suitable license is converted, validated and tested offline on real Android hardware.


## Original WARDROBE AI models

The project now contains original model source code and from-scratch training entry points:
- `training/wardrobe_tryon_model.py` — original conditional diffusion U-Net for virtual try-on.
- `training/train_wardrobe_tryon.py` — trains only from random initialization on legally usable paired person/garment/target triplets.
- `training/infer_wardrobe_tryon.py` — local inference from a trained checkpoint.
- `training/train_wardrobe_vision_from_scratch.py` — trains the fashion segmentation model with `pretrained=False`.

These are source code and training pipelines, not trained production models. No new checkpoint or measured try-on quality is claimed yet. Real training requires a rights-cleared paired dataset and suitable GPU compute. See `docs/OUR_OWN_MODELS.md`.


## Next virtual try-on experiment (FASHN VTON 1.5)

The failed from-scratch v3 model is retained for reference but is no longer the selected path. A separate GPU Colab test notebook and evaluation/licensing report are available on branch `experiment/fashn-vton-1-5-colab`:
- `training/WARDROBE_AI_FASHN_VTON_15_TEST.ipynb`
- `docs/FASHN_VTON_15_EVALUATION.md`

This is a research evaluation only. FASHN's core VTON code/weights declare Apache-2.0, but its human-parser dependency has separate NVIDIA license terms. No Android integration or visual quality is claimed until real-photo tests pass.


### Parser-free FASHN flat-lay experiment

The FASHN Colab test now patches out the upstream human parser for the supported wardrobe use case (`segmentation_free=True` + `garment_photo_type='flat-lay'`). It removes the parser dependency and parser-weight download rather than silently relying on the restricted NVIDIA SegFormer-derived parser. Model-worn garment photos are intentionally unsupported in this route. See `training/patch_fashn_parser_free.py` and `docs/FASHN_VTON_15_EVALUATION.md`. This is still a GPU research test, not a verified Android implementation.
