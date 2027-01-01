import os

import pytest
from artifact_experiment._impl.backends.mlflow.adapter import MlflowRunAdapter
from artifact_experiment._impl.backends.mlflow.loggers.scores import MlflowScoreLogger
from pytest_mock import MockerFixture


@pytest.mark.parametrize("n_logged, expected_step", [(0, 1), (2, 3)])
def test_log_valid(mocker: MockerFixture, n_logged: int, expected_step: int) -> None:
    run = mocker.Mock(spec_set=MlflowRunAdapter)
    run.get_ls_score_history.return_value = [mocker.sentinel.metric] * n_logged
    MlflowScoreLogger(run=run).log(item_name="LOSS", item=0.5)
    path = os.path.join("artifacts", "scores", "LOSS")
    run.get_ls_score_history.assert_called_once_with(backend_path=path)
    run.log_score.assert_called_once_with(backend_path=path, value=0.5, step=expected_step)
