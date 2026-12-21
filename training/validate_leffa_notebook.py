import json
from pathlib import Path

notebook_path = Path("training/WARDROBE_AI_LEFFA_QUALITY_TEST.ipynb")
nb = json.loads(notebook_path.read_text(encoding="utf-8"))
assert nb.get("nbformat") == 4
cells = nb.get("cells", [])
assert len(cells) >= 5
source = "\\n".join("".join(cell.get("source", [])) for cell in cells)
required = [
    "torch.cuda.is_available()",
    "https://github.com/franciszzj/Leffa.git",
    "uv python install 3.10",
    "uv venv --python 3.10",
    "uv pip install --python .venv/bin/python -r requirements.txt",
    "patch_leffa_colab.py",
    "MPLBACKEND",
    "app.py",
    "VITON-HD",
    "commercial distribution",
]
for token in required:
    assert token in source, f"Missing required notebook content: {token}"
assert all(cell.get("cell_type") in {"markdown", "code"} for cell in cells)

patch_path = Path("training/patch_leffa_colab.py")
patch = patch_path.read_text(encoding="utf-8")
compile(patch, str(patch_path), "exec")
assert "self.mask_predictor = AutoMasker" not in patch
assert "vt_model_dc = LeffaModel" not in patch
assert "pt_model = LeffaModel" not in patch
assert "self.vt_inference_hd = LeffaInference(model=vt_model_hd)" in patch
print(f"Leffa notebook and memory patch validated: {len(cells)} notebook cells.")
