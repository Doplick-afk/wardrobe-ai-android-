#!/usr/bin/env python3
"""Remove the restricted human-parser dependency for the supported flat-lay path.

This patch is intentionally narrow: it only supports segmentation_free=True and
garment_photo_type='flat-lay'. Other modes fail closed instead of silently
running with incomplete segmentation.
"""
import os
from pathlib import Path

root = Path(os.environ.get("FASHN_VTON_ROOT", "/content/fashn-vton-1.5"))
pipeline_path = root / "src/fashn_vton/pipeline.py"
agnostic_path = root / "src/fashn_vton/preprocessing/agnostic.py"
pyproject_path = root / "pyproject.toml"

pipeline = pipeline_path.read_text(encoding="utf-8")
replacements = [
    (
        "from fashn_human_parser import CATEGORY_TO_BODY_COVERAGE, FashnHumanParser\n",
        "",
    ),
    (
        "    BODY_COVERAGE_TO_FASHN_LABELS,\n    FASHN_LABELS_TO_IDS,\n",
        "",
    ),
    ("        self._setup_hp_model()\n", ""),
    (
        "        self.hp_model = FashnHumanParser(device=hp_device)\n",
        "",
    ),
    (
        "        person_seg_pred = self.hp_model.predict(person_image_np)\n"
        "        garment_seg_pred = self.hp_model.predict(garment_image_np)\n",
        "        # Parser-free path: both downstream mask operations are disabled.\n"
        "        person_seg_pred = np.zeros(person_image_np.shape[:2], dtype=np.uint8)\n"
        "        garment_seg_pred = np.zeros(garment_image_np.shape[:2], dtype=np.uint8)\n",
    ),
    (
        "        body_coverage = CATEGORY_TO_BODY_COVERAGE.get(category)\n"
        "        labels_to_segment = BODY_COVERAGE_TO_FASHN_LABELS.get(body_coverage)\n"
        "        labels_to_segment_indices = [FASHN_LABELS_TO_IDS[label] for label in labels_to_segment]\n",
        "        body_coverage = {'tops': 'upper', 'bottoms': 'lower', 'one-pieces': 'full'}[category]\n"
        "        labels_to_segment_indices = []  # unused when disable_masking=True\n",
    ),
]
for old, new in replacements:
    if old not in pipeline:
        raise RuntimeError(f"Expected upstream pipeline snippet not found: {old[:100]!r}")
    pipeline = pipeline.replace(old, new, 1)

start_marker = "    def _setup_hp_model(self):\n"
if start_marker not in pipeline:
    raise RuntimeError("Human parser setup method not found")
start = pipeline.index(start_marker)
end = pipeline.index("    @torch.inference_mode()", start)
pipeline = pipeline[:start] + pipeline[end:]

guard = (
    "        if not segmentation_free or garment_photo_type != 'flat-lay':\n"
    "            raise ValueError('This parser-free build only supports segmentation_free=True and garment_photo_type=flat-lay.')\n"
)
call_marker = "        # Set seed\n"
if call_marker not in pipeline:
    raise RuntimeError("Inference entry point marker not found")
pipeline = pipeline.replace(call_marker, guard + "\n" + call_marker, 1)
pipeline_path.write_text(pipeline, encoding="utf-8")

agnostic = agnostic_path.read_text(encoding="utf-8")
old_imports = (
    "from fashn_human_parser import BODY_COVERAGE_TO_LABELS, IDENTITY_LABELS, LABELS_TO_IDS\n\n"
    "from ..utils import setup_logger\n"
)
new_imports = (
    "from ..utils import setup_logger\n\n"
    "# Parser-free flat-lay mode returns before these maps are consulted.\n"
)
if old_imports not in agnostic:
    raise RuntimeError("Expected parser imports in agnostic.py were not found")
agnostic = agnostic.replace(old_imports, new_imports, 1)
agnostic = agnostic.replace(
    "FASHN_LABELS_TO_IDS = LABELS_TO_IDS\n"
    "BODY_COVERAGE_TO_FASHN_LABELS = BODY_COVERAGE_TO_LABELS\n"
    "IDENTITY_FASHN_LABELS = tuple(IDENTITY_LABELS)\n",
    "FASHN_LABELS_TO_IDS = {}\n"
    "BODY_COVERAGE_TO_FASHN_LABELS = {}\n"
    "IDENTITY_FASHN_LABELS = ()\n",
    1,
)
agnostic = agnostic.replace("# Re-export constants from fashn_human_parser for convenience", "# Compatibility constants for the preprocessing package.", 1)
agnostic_path.write_text(agnostic, encoding="utf-8")

pyproject = pyproject_path.read_text(encoding="utf-8")
dependency = '    "fashn-human-parser>=0.1.1",\n'
if dependency not in pyproject:
    raise RuntimeError("Human-parser dependency line not found in pyproject.toml")
pyproject_path.write_text(pyproject.replace(dependency, "", 1), encoding="utf-8")

# The upstream downloader otherwise imports and downloads the restricted parser.
downloader_path = root / "scripts/download_weights.py"
downloader = downloader_path.read_text(encoding="utf-8")
call = "    download_human_parser()\n"
if call not in downloader:
    raise RuntimeError("Human-parser download call not found in downloader")
downloader_path.write_text(downloader.replace(call, "    print(\"Skipping restricted human parser: parser-free flat-lay mode is active.\")\n", 1), encoding="utf-8")

# Fail closed: no remaining import of the restricted parser in runtime source.
for path in (pipeline_path, agnostic_path, pyproject_path):
    if "fashn_human_parser" in path.read_text(encoding="utf-8"):
        raise RuntimeError(f"Restricted parser reference remains in {path}")
print("PASS: FASHN parser-free flat-lay path patched; parser dependency removed.")
