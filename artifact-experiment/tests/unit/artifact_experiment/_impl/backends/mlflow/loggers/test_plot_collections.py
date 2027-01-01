import pytest
from artifact_experiment._impl.backends.mlflow.adapter import MlflowRunAdapter
from artifact_experiment._impl.backends.mlflow.loggers.plot_collections import (
    MlflowPlotCollectionLogger,
)
from matplotlib.figure import Figure
from pytest_mock import MockerFixture

from tests._support.tracking.uploads import UploadRecorder


@pytest.mark.parametrize("n_logged, expected_step", [(0, 1), (2, 3)])
def test_log_valid(mocker: MockerFixture, n_logged: int, expected_step: int) -> None:
    run = mocker.Mock(spec_set=MlflowRunAdapter)
    run.get_ls_artifact_info.return_value = [mocker.sentinel.info] * n_logged
    run.log_file = UploadRecorder()
    MlflowPlotCollectionLogger(run=run).log(
        item_name="RESULT",
        item={"first": Figure(figsize=(1, 1)), "second": Figure(figsize=(1, 1))},
    )
    backend_dir = f"artifacts/plot_collections/RESULT/{expected_step}"
    assert [record[:2] for record in run.log_file.records] == [
        (backend_dir, "first.png"),
        (backend_dir, "second.png"),
    ]
    for _, _, content in run.log_file.records:
        assert content.startswith(b"\x89PNG")
