# WARDROBE AI — Product and QA audit

Audit date: 2026-12-20

## Latest UI fix

- Moved all in-app toast notifications from the bottom edge to the top safe area, below the Android status bar. Added an accessible polite live region and high-contrast violet styling. The change is included in commit `e7f9cd2c5cd290eab59f5cde28c7d576d48cc165`.

## Current application scope

- Capacitor Android shell around the local web application in `www/index.html`.
- Dark Luxury visual direction with charcoal surfaces and warm gold accents.
- Main areas: Overview, My wardrobe, Stylist, Virtual fitting room, Planner, Style profile.
- Wardrobe metadata is stored locally in browser storage; compressed clothing photo Blobs are stored separately in IndexedDB.
- Existing data-URL garment photos are migrated to IndexedDB without deleting wardrobe entries.
- Personal fitting photo is stored as a Blob in IndexedDB on the device.
- No account backend or cloud photo upload is implemented.

## Changes in this pass

- Reworked mobile navigation into a fixed bottom navigation bar with Android safe-area spacing.
- Added mobile layout adjustments for the dashboard, cards, toolbar, and fitting room.
- Localized primary navigation and key interface copy into Russian.
- Added migration to clear only the four known demo seed items when they are the only items in the existing local collection.
- Replaced the generic ML Kit labeler with a native ONNX Runtime Android bridge for a dedicated 13-class YOLO26s-seg fashion model. The APK build downloads pinned Apache-2.0 model weights and verifies SHA-256 before bundling them. Added Fashionpedia license-filtered dataset preparation and fine-tuning scripts; no custom checkpoint has yet been trained.
- Added client-side photo resizing and JPEG compression before saving wardrobe photos.
- Added automated HTML/JavaScript integrity checks to the Android build workflow.

## Automated checks

The CI check validates:
- Inline JavaScript syntax.
- Unique HTML element IDs.
- Navigation targets have matching page sections.
- Critical wardrobe and fitting-room controls exist.
- No hard-coded localhost-only recognition API endpoint remains.

## Known limitations — do not present as completed

1. **Clothing recognition AI:** a dedicated 13-class YOLO26s-seg ONNX fashion model is bundled by the Android build pipeline and is invoked through ONNX Runtime Android. Model-card metrics are author-reported and not independently verified. Real-device offline inference and output-tensor validation are still required; segmentation-mask decoding is not yet exposed in the UI. Browser preview cannot call the native Android bridge.
2. **Virtual try-on generation:** the fitting screen stores a personal photo and selected garments, but no generative try-on model is connected. It does not generate a fitted image.
3. **Stylist:** current outfit suggestions are deterministic rules, not a trained AI stylist.
4. **Planner:** reminders are stored locally; there is no calendar integration.
5. **Storage:** wardrobe metadata uses localStorage and garment/person photo Blobs use IndexedDB. This is local-only and not yet a robust multi-device database.
6. **Language:** primary navigation and core screen copy are Russian; some category names, helper strings, and remaining copy may still be English.

## Next engineering priorities

1. Run the new CI validation and Android build; fix every failing check.
2. Validate the bundled fashion ONNX bridge on a real Android phone with airplane mode enabled; refine output decoding, garment-label mapping, and confidence thresholds.
3. Verify fashion ONNX output tensor shapes and decoder behavior on Android; add segmentation-mask decoding and aspect-preserving preprocessing.
4. Integrate a compatible on-device virtual try-on model only after checking its license and Android memory/runtime requirements.
5. Run the Fashionpedia fine-tuning pipeline on a suitable GPU, evaluate class-level metrics, and promote only a validated checkpoint; add pose/person segmentation, garment masking, model versioning, and offline inference tests.
6. Perform real-device UI checks for Android status/navigation bars, keyboard behavior, file picker/camera, and long scrolling.

## Release gate

Do not call this a production AI product until garment recognition and image generation run successfully on a real Android device with network disabled after model installation.
