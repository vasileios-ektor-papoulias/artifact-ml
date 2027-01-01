import json
from pathlib import Path


def read_code_cells(filepath: Path) -> list[str]:
    notebook = json.loads(s=filepath.read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
