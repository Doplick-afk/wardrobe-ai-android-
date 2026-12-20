# WARDROBE AI — photo-based manual QA

## Test pair supplied in the conversation

The two source photos are used as a manual test scenario. They are intentionally not copied into the Git repository: the full-body portrait is personal data, and keeping it in source control is unnecessary.

### Garment input
- A single black tailored blazer, photographed separately against a plain white background.
- Expected category: jacket / blazer (upper-body outer layer).
- Expected dominant colour: black.
- Expected garment attributes: long sleeves, notched lapels, single-button front, two flap pockets.
- Test: add the photo from the Android gallery, enter or confirm the item name and category, save, leave the app, reopen it, and confirm the garment thumbnail remains visible.

### Person input
- A full-length outdoor portrait, person facing the camera, with most of the body visible.
- The person is currently wearing a brown quilted jacket and blue jeans.
- Test: upload the portrait in Virtual Fitting Room, navigate away and back, and confirm the portrait remains available locally.

## Current expected behaviour
1. The garment image is compressed on selection and stored as a Blob in IndexedDB.
2. Wardrobe metadata is stored in localStorage; the photo itself is not stored as a large data URL there.
3. The fitting-room portrait is stored as a Blob in IndexedDB.
4. Selected garment IDs persist locally between app sessions.
5. The current build does not generate a virtual try-on image. Pressing the try-on action must explain that the generation model is not installed and must not display a fabricated result.

## Manual acceptance checklist
- [ ] Add the blazer from the gallery.
- [ ] Confirm the blazer thumbnail appears in My Wardrobe.
- [ ] Close and reopen the app; confirm the blazer is still present.
- [ ] Upload the full-length portrait in Virtual Fitting Room.
- [ ] Navigate to another tab and back; confirm the portrait is still present.
- [ ] Select the blazer and confirm its selection remains checked.
- [ ] Press Try On; confirm the app clearly reports that the local generation model is not installed.
- [ ] Remove the garment and verify its local photo is deleted too.
- [ ] Remove the personal portrait and verify the preview disappears.

## Not yet implemented
- On-device garment classification and attribute extraction.
- Person parsing / pose estimation.
- Local virtual try-on model integration and Android inference runtime.
- Generated image quality and performance tests on target Android hardware.
