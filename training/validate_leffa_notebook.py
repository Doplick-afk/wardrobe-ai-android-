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
    ".venv/bin/python -u app.py",
    "VITON-HD",
    "commercial distribution",
]
for token in required:
    assert token in source, f"Missing required notebook content: {token}"
assert all(cell.get("cell_type") in {"markdown", "code"} for cell in cells)
print(f"Leffa Colab notebook valid: {len(cells)} cells; Python 3.10 environment, GPU guard, official source, inference launch and license warning present.")
