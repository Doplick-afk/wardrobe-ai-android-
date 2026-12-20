# WARDROBE AI — Android test build

Private Android wrapper for the WARDROBE AI Dark Luxury web prototype.

## Build
GitHub Actions builds a debug APK on every push to main or manually from Actions → Build WARDROBE AI Android APK. Download the `wardrobe-ai-debug-apk` artifact.

## Current scope
This first Android package wraps the existing responsive web prototype in a Capacitor WebView. Wardrobe metadata is stored locally; clothing and personal photos are stored in IndexedDB on the device. Existing wardrobe photo data is migrated locally. No cloud account or backend is included. The Android package includes a general-purpose on-device image-labeling model for initial garment suggestions; dedicated fashion recognition and virtual try-on generation remain under development. Treat this as a test build, not a production release.

## Mobile interface refresh

The app now uses a dark violet visual system inspired by the approved mobile reference: five primary bottom-navigation destinations, violet active states and actions, rounded wardrobe cards, compact mobile spacing, and a two-column fitting-room layout on standard phone widths. Planner remains reachable from the Profile screen. System browser chrome uses the matching dark theme. The fitting-room UI still reports honestly that local generative try-on is not installed; no synthetic result is shown.

## On-device garment photo analysis

The Android APK now includes a native bridge to the bundled Google ML Kit Image Labeling model. After installation, image labels are produced on the device without uploading the photo. The UI maps some returned labels to wardrobe categories and estimates a dominant colour locally. This is a general-purpose image-labeling model, not a specialist fashion classifier; the user must confirm the suggested category and colour. The web preview does not have access to the Android native model.

Virtual try-on generation is still not implemented: the fitting room stores the portrait and garment selections locally but does not yet synthesize a changed outfit. Do not treat the saved selection screen as a generated try-on.

## Notifications

In-app toast notifications are displayed at the top of the screen, respecting the Android status-bar safe area, with an accessible live announcement.

## WARDROBE AI Fashion Vision

The Android build now bundles a dedicated 13-class YOLO26s-seg ONNX fashion model (Apache-2.0 as declared by its model card) and ONNX Runtime Android. The model weights are fetched during CI and verified against a pinned SHA-256 checksum. Inference is designed to run locally on the phone after installation; photos are not sent to an inference API. The model card reports mAP50 0.55 and 0.43 mAP50-95, but these metrics have not been independently reproduced on our app or the target phone. The current native decoder returns category detections from the model's first output; pixel-level mask decoding and aspect-preserving preprocessing remain engineering work.

Training scripts are in `training/`. They prepare a Fashionpedia subset with explicit CC BY 4.0 image-license filtering and a held-out validation split, then fine-tune the 13-class checkpoint. No new WARDROBE AI checkpoint is claimed until an actual GPU training run and evaluation are completed. See `docs/WARDROBE_AI_VISION.md`.
