import json
from pathlib import Path

path = Path("training/WARDROBE_AI_LEFFA_QUALITY_TEST.ipynb")
nb = json.loads(path.read_text(encoding="utf-8"))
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
    "app.py",\n    "patch_leffa_colab.py",\n    "MPLBACKEND",\n
    "VITON-HD",
    "commercial distribution",
]
for token in required:
    assert token in source, f"Missing required notebook content: {token}"
assert all(cell.get("cell_type") in {"markdown", "code"} for cell in cells)
print(f"Leffa Colab notebook valid: {len(cells)} cells; Python 3.10 environment, GPU guard, official source, inference launch and license warning present.")
\npatch = Path("training/patch_leffa_colab.py").read_text(encoding="utf-8")\ncompile(patch, "patch_leffa_colab.py", "exec")\nfor token in ["AutoMasker", "vt_model_dc", "pt_model", "self.vt_inference_hd"]:\n    if token == "AutoMasker":\n        assert "self.mask_predictor = AutoMasker" not in patch\n    elif token == "vt_model_dc":\n        assert "vt_model_dc = LeffaModel" not in patch\n    elif token == "pt_model":\n        assert "pt_model = LeffaModel" not in patch\n    else:\n        assert token in patch\nprint("Memory-reduced Leffa patch syntax and single-pipeline checks passed.")\n