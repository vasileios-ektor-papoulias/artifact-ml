import os

import pytest
from artifact_experiment._impl.backends.mlflow.adapter import MlflowRunAdapter
from artifact_experiment._impl.backends.mlflow.loggers.plots import MlflowPlotLogger
from matplotlib.figure import Figure
from pytest_mock import MockerFixture

from tests._support.tracking.uploads import UploadRecorder


@pytest.mark.parametrize("n_logged, expected_step", [(0, 1), (2, 3)])
def test_log_valid(mocker: MockerFixture, n_logged: int, expected_step: int) -> None:
    run = mocker.Mock(spec_set=MlflowRunAdapter)
    run.get_ls_artifact_info.return_value = [mocker.sentinel.info] * n_logged
    run.log_file = UploadRecorder()
    MlflowPlotLogger(run=run).log(item_name="RESULT", item=Figure(figsize=(1, 1)))
    run.get_ls_artifact_info.assert_called_once_with(
        backend_path=os.path.join("artifacts", "plots", "RESULT")
    )
    assert len(run.log_file.records) == 1
    backend_dir, filename, content = run.log_file.records[0]
    assert backend_dir == "artifacts/plots/RESULT"
    assert filename == f"{expected_step}.png"
    assert content.startswith(b"\x89PNG")
