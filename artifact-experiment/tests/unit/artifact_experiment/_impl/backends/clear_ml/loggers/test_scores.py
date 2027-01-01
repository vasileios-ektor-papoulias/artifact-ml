import os

import pytest
from artifact_experiment._impl.backends.clear_ml.adapter import ClearMLRunAdapter
from artifact_experiment._impl.backends.clear_ml.loggers.scores import ClearMLScoreLogger
from artifact_experiment._impl.backends.clear_ml.stores.scores import ClearMLScoreStore
from pytest_mock import MockerFixture

PATH = os.path.join("artifacts", "scores", "LOSS")


@pytest.mark.parametrize(
    "raw_store_data, expected_iteration",
    [
        ({}, 0),
        ({PATH: {"another": {"x": [0.0], "y": [1.0]}}}, 0),
        ({PATH: {"score": {"x": [0.0, 1.0], "y": [1.0, 0.75]}}}, 2),
    ],
)
def test_log_valid(
    mocker: MockerFixture,
    raw_store_data: dict[str, dict[str, dict[str, list[float]]]],
    expected_iteration: int,
) -> None:
    run = mocker.Mock(spec_set=ClearMLRunAdapter)
    run.get_exported_scores.return_value = ClearMLScoreStore.build(raw_store_data=raw_store_data)
    ClearMLScoreLogger(run=run).log(item_name="LOSS", item=0.5)
    run.log_score.assert_called_once_with(
        value=0.5, title=PATH, series="score", iteration=expected_iteration
    )
