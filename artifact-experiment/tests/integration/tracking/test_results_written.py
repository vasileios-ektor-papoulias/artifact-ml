from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from artifact_experiment.tracking import (
    FilesystemTrackingClient,
    InMemoryTrackingClient,
    TrackingClient,
)

N_STEPS = 50


def _log_scores(client: TrackingClient) -> None:
    for step in range(N_STEPS):
        client.log_score(score=float(step), name="LOSS")
        client.log_array(array=np.array([step]), name="WEIGHTS")
    client.stop()


def _read_in_memory() -> tuple[list[float], list[int]]:
    client = InMemoryTrackingClient.build(experiment_id="experiment", run_id="run")
    _log_scores(client=client)
    return list(client.run.ls_scores), [int(array[0]) for array in client.run.ls_arrays]


def _read_filesystem() -> tuple[list[float], list[int]]:
    client = FilesystemTrackingClient.build(experiment_id="experiment", run_id="run")
    _log_scores(client=client)
    artifacts_dir = Path(client.run_dir) / "artifacts"
    scores = pd.read_csv(artifacts_dir / "scores" / "LOSS")["value"].to_list()
    arrays = [
        int(np.load(artifacts_dir / "arrays" / "WEIGHTS" / f"{step}.npy")[0])
        for step in range(N_STEPS)
    ]
    return scores, arrays


@pytest.mark.parametrize("read_results", [_read_in_memory, _read_filesystem])
def test_stop_writes_all_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    read_results: Callable[[], tuple[list[float], list[int]]],
) -> None:
    monkeypatch.setattr(target=Path, name="home", value=lambda: tmp_path)
    scores, arrays = read_results()
    assert scores == [float(step) for step in range(N_STEPS)]
    assert arrays == list(range(N_STEPS))
