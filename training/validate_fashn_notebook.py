#!/usr/bin/env python3
"""Static validation for the FASHN VTON parser-free Colab notebook."""
import json
from pathlib import Path

path = Path(__file__).with_name("WARDROBE_AI_FASHN_VTON_15_TEST.ipynb")
notebook = json.loads(path.read_text(encoding="utf-8"))
assert notebook.get("nbformat") == 4, "Expected nbformat 4"
cells = notebook.get("cells", [])
assert cells, "Notebook has no cells"
code_cells = [cell for cell in cells if cell.get("cell_type") == "code"]
assert len(code_cells) >= 4, "Expected setup, upload, inference and download code cells"
for index, cell in enumerate(code_cells):
    source = "".join(cell.get("source", []))
    compile(source, f"{path.name}:cell-{index}", "exec")

all_source = "\n".join("".join(cell.get("source", [])) for cell in cells)
for required in (
    "patch_fashn_parser_free.py",
    "scripts/download_weights.py",
    "from fashn_vton import TryOnPipeline",
    "garment_photo_type='flat-lay'",
    "segmentation_free=True",
    "num_timesteps=num_timesteps",
    "out.save('/content/wardrobe-ai-fashn-result.png')",
):
    assert required in all_source, f"Missing required inference step: {required}"
patch_script = path.with_name("patch_fashn_parser_free.py").read_text(encoding="utf-8")
assert "This parser-free build only supports segmentation_free=True and garment_photo_type=flat-lay." in patch_script
print(f"PASS: {path.name} JSON valid; {len(code_cells)} code cells compile; parser-free inference contract present.")
