import os
from pathlib import Path

import pytest
from jupyter_client.blocking.client import BlockingKernelClient
from jupyter_client.manager import run_kernel

from tests._support.notebooks import read_code_cells

DEMOS_DIR = Path(__file__).parents[3] / "demos"
CELL_TIMEOUT_SECONDS = 300
TRACKER_PREFIXES = ("CLEARML_", "TRAINS_", "MLFLOW_")
CLOSED_PROXY = "http://127.0.0.1:9"


@pytest.fixture
def environment(tmp_path: Path) -> dict[str, str]:
    (tmp_path / "clearml.conf").touch()
    inherited = {
        name: value
        for name, value in os.environ.items()
        if not name.upper().startswith(TRACKER_PREFIXES) and not name.upper().endswith("_PROXY")
    }
    return {
        **inherited,
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "HTTP_PROXY": CLOSED_PROXY,
        "HTTPS_PROXY": CLOSED_PROXY,
        "MLFLOW_TRACKING_URI": (tmp_path / "mlruns").as_uri(),
        "CLEARML_CONFIG_FILE": str(tmp_path / "clearml.conf"),
        "CLEARML_OFFLINE_MODE": "1",
    }


@pytest.mark.parametrize(
    "filepath", sorted(DEMOS_DIR.glob(pattern="*.ipynb")), ids=lambda path: path.stem
)
def test_notebook_runs(tmp_path: Path, filepath: Path, environment: dict[str, str]) -> None:
    code_cells = read_code_cells(filepath=filepath)
    assert code_cells
    with run_kernel(cwd=str(filepath.parent), env=environment) as client:
        assert isinstance(client, BlockingKernelClient)
        for code_cell in code_cells:
            reply = client.execute_interactive(
                code=code_cell, timeout=CELL_TIMEOUT_SECONDS, output_hook=lambda message: None
            )
            content = reply["content"]
            assert content["status"] == "ok", "\n".join(content.get("traceback", [code_cell]))
    for directory in ["artifact_ml", "mlruns"]:
        assert list((tmp_path / directory).rglob(pattern="*.png"))
