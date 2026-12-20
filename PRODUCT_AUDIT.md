# WARDROBE AI — Product and QA audit

Audit date: 2026-12-20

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
- Replaced the dead localhost-only recognition request with an explicit unavailable-model message. The app no longer suggests that a local API is running.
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

1. **Clothing recognition AI:** no on-device recognition model is bundled yet.
2. **Virtual try-on generation:** the fitting screen stores a personal photo and selected garments, but no generative try-on model is connected. It does not generate a fitted image.
3. **Stylist:** current outfit suggestions are deterministic rules, not a trained AI stylist.
4. **Planner:** reminders are stored locally; there is no calendar integration.
5. **Storage:** wardrobe metadata uses localStorage and garment/person photo Blobs use IndexedDB. This is local-only and not yet a robust multi-device database.
6. **Language:** primary navigation and core screen copy are Russian; some category names, helper strings, and remaining copy may still be English.

## Next engineering priorities

1. Run the new CI validation and Android build; fix every failing check.
2. Add a real on-device clothing classifier and verify its model license, size, Android runtime compatibility, and offline behavior.
4. Integrate a compatible on-device virtual try-on model only after checking its license and Android memory/runtime requirements.
5. Add photo preprocessing, pose/person segmentation, garment masking, model download progress, model versioning, and an offline inference test.
6. Perform real-device UI checks for Android status/navigation bars, keyboard behavior, file picker/camera, and long scrolling.

## Release gate

Do not call this a production AI product until garment recognition and image generation run successfully on a real Android device with network disabled after model installation.
