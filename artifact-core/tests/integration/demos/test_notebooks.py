import json
from pathlib import Path

import pytest
from jupyter_client.blocking.client import BlockingKernelClient
from jupyter_client.manager import run_kernel

DEMOS_DIR = Path(__file__).parents[3] / "demos"
CELL_TIMEOUT_SECONDS = 300


def _read_code_cells(filepath: Path) -> list[str]:
    notebook = json.loads(filepath.read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


@pytest.mark.parametrize(
    "filepath",
    sorted(DEMOS_DIR.rglob("*.ipynb")),
    ids=lambda filepath: filepath.relative_to(DEMOS_DIR).as_posix(),
)
def test_notebook_runs(filepath: Path) -> None:
    code_cells = _read_code_cells(filepath=filepath)
    assert code_cells
    with run_kernel(cwd=str(filepath.parent)) as client:
        assert isinstance(client, BlockingKernelClient)
        for code_cell in code_cells:
            reply = client.execute_interactive(
                code=code_cell, timeout=CELL_TIMEOUT_SECONDS, output_hook=lambda message: None
            )
            content = reply["content"]
            assert content["status"] == "ok", "\n".join(content.get("traceback", [code_cell]))
