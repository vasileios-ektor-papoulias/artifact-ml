from pathlib import Path

import pytest
from artifact_experiment._impl.backends.in_memory.client import InMemoryTrackingClient
from artifact_experiment._impl.backends.in_memory.native_run import InMemoryRun

from tests._support.tracking.results import RESULTS


@pytest.mark.parametrize("from_native_run", [False, True])
def test_build_valid(from_native_run: bool) -> None:
    if from_native_run:
        client = InMemoryTrackingClient.from_native_run(
            native_run=InMemoryRun(experiment_id="experiment", run_id="run")
        )
    else:
        client = InMemoryTrackingClient.build(experiment_id="experiment", run_id="run")
    assert client.run.experiment_id == "experiment"
    assert client.run.run_id == "run"
    assert client.run.is_active
    client.stop()
    assert not client.run.is_active


@pytest.mark.parametrize("result", RESULTS)
def test_log_valid(result: str) -> None:
    client = InMemoryTrackingClient.build(experiment_id="experiment", run_id="run")
    for _ in range(2):
        getattr(client, f"log_{result}")(**{result: RESULTS[result]}, name="RESULT")
    client.stop()
    path = f"experiment/run/{result}s/RESULT"
    assert list(getattr(client.run, f"{result}s")) == [f"{path}/1", f"{path}/2"]


def test_log_file_valid(tmp_path: Path) -> None:
    source_path = tmp_path / "model.pt"
    source_path.touch()
    client = InMemoryTrackingClient.build(experiment_id="experiment", run_id="run")
    for _ in range(2):
        client.log_file(path_source=str(source_path), name="MODEL")
    client.stop()
    assert list(client.uploaded_files) == ["experiment/run/MODEL/1", "experiment/run/MODEL/2"]
    assert client.uploaded_files == client.run.files
