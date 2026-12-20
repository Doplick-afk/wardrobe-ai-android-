"""Apply a small, auditable WARDROBE AI patch to the pinned FASHN VTON source.

The patch keeps upstream Apache-2.0 code and weights, but removes runtime use of
the separately licensed non-commercial human-parser model. Only the supported
maskless-person + flat-lay-garment path is exposed by our API.
"""
from pathlib import Path

root = Path("/opt/fashn-vton/src/fashn_vton")
pipeline = root / "pipeline.py"
text = pipeline.read_text(encoding="utf-8")

replacements = [
    (
        "        self._setup_hp_model()",
        "        # WARDROBE AI MODIFICATION: parser omitted; maskless + flat-lay path does not need it.\n        self.hp_model = None",
    ),
    (
        "        person_seg_pred = self.hp_model.predict(person_image_np)\n        garment_seg_pred = self.hp_model.predict(garment_image_np)",
        "        # WARDROBE AI MODIFICATION: no semantic parser is used. This is safe only\n"
        "        # because our API forces segmentation_free=True and garment_photo_type='flat-lay'.\n"
        "        person_seg_pred = None\n"
        "        garment_seg_pred = None",
    ),
    (
        "            seg_pred=person_seg_pred.copy(),",
        "            seg_pred=person_seg_pred,  # WARDROBE AI: unused when disable_masking=True",
    ),
]
for old, new in replacements:
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"Expected exactly one occurrence of patch target, found {count}: {old[:80]!r}")
    text = text.replace(old, new)

pipeline.write_text(text, encoding="utf-8")
print("Applied WARDROBE AI parser-free FASHN patch.")
