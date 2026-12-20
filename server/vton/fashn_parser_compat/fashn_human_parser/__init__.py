"""WARDROBE AI compatibility shim.

This module deliberately provides only the label metadata imported by FASHN VTON.
It does NOT include or load the FASHN Human Parser model (whose weights inherit
a non-commercial NVIDIA license). WARDROBE AI runs FASHN in segmentation-free
person mode and flat-lay garment mode, so semantic parser inference is bypassed.
"""
IDS_TO_LABELS = {
    0: "background", 1: "face", 2: "hair", 3: "top", 4: "dress", 5: "skirt",
    6: "pants", 7: "belt", 8: "bag", 9: "hat", 10: "scarf", 11: "glasses",
    12: "arms", 13: "hands", 14: "legs", 15: "feet", 16: "torso", 17: "jewelry",
}
LABELS_TO_IDS = {label: idx for idx, label in IDS_TO_LABELS.items()}
CATEGORY_TO_BODY_COVERAGE = {"tops": "upper", "bottoms": "lower", "one-pieces": "full"}
BODY_COVERAGE_TO_LABELS = {
    "upper": ["top", "dress", "scarf"],
    "lower": ["skirt", "pants", "belt"],
    "full": ["top", "dress", "scarf", "skirt", "pants", "belt"],
}
IDENTITY_LABELS = ["face", "hair", "jewelry", "bag", "glasses", "hat"]


class FashnHumanParser:
    """Intentionally unavailable: use segmentation_free + flat-lay mode."""
    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "The non-commercial FASHN Human Parser is excluded from WARDROBE AI. "
            "Use segmentation_free=True and garment_photo_type='flat-lay'."
        )
