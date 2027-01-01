import os

import pytest
from artifact_experiment._impl.backends.mlflow.adapter import MlflowRunAdapter
from artifact_experiment._impl.backends.mlflow.loggers.score_collections import (
    MlflowScoreCollectionLogger,
)
from pytest_mock import MockerFixture


@pytest.mark.parametrize(
    "n_logged, expected_step",
    [
        ({"first": 0, "second": 0}, 1),
        ({"first": 2, "second": 2}, 3),
        ({"first": 1, "second": 4}, 5),
    ],
)
def test_log_valid(mocker: MockerFixture, n_logged: dict[str, int], expected_step: int) -> None:
    run = mocker.Mock(spec_set=MlflowRunAdapter)
    run.get_ls_score_history.side_effect = (
        lambda backend_path: [mocker.sentinel.metric] * (n_logged[os.path.basename(backend_path)])
    )
    MlflowScoreCollectionLogger(run=run).log(
        item_name="LOSSES", item={"first": 0.5, "second": 0.25}
    )
    path = os.path.join("artifacts", "score_collections", "LOSSES")
    assert run.log_score.call_args_list == [
        mocker.call(backend_path=os.path.join(path, "first"), value=0.5, step=expected_step),
        mocker.call(backend_path=os.path.join(path, "second"), value=0.25, step=expected_step),
    ]


def test_log_names_mlflow_refuses(mocker: MockerFixture) -> None:
    run = mocker.Mock(spec_set=MlflowRunAdapter)
    run.get_ls_score_history.return_value = []
    MlflowScoreCollectionLogger(run=run).log(
        item_name="LOSSES", item={"cat (wild)": 1, "R&D": 2, "n/a": 3, "two words": 4}
    )
    logged = {
        os.path.basename(call.kwargs["backend_path"]): call.kwargs["value"]
        for call in run.log_score.call_args_list
    }
    assert logged == {"cat _wild_": 1, "R_D": 2, "n_a": 3, "two words": 4}
