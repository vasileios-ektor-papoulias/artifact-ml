import os

import pytest
from artifact_experiment._impl.backends.clear_ml.adapter import ClearMLRunAdapter
from artifact_experiment._impl.backends.clear_ml.loggers.scores import ClearMLScoreLogger
from artifact_experiment._impl.backends.clear_ml.stores.scores import ClearMLScoreStore
from pytest_mock import MockerFixture

PATH = os.path.join("artifacts", "scores", "LOSS")


@pytest.mark.parametrize(
    "raw_store_data, expected_first",
    [
        ({}, 0),
        ({PATH: {"another": {"x": [0], "y": [1.0]}}}, 0),
        ({PATH: {"score": {"x": [0, 1], "y": [1.0, 0.75]}}}, 2),
        ({PATH: {"score": {"x": [3], "y": [1.0]}}}, 4),
    ],
)
def test_log_valid(
    mocker: MockerFixture,
    raw_store_data: dict[str, dict[str, dict[str, list[float]]]],
    expected_first: int,
) -> None:
    run = mocker.Mock(spec_set=ClearMLRunAdapter)
    run.get_exported_scores.return_value = ClearMLScoreStore.build(raw_store_data=raw_store_data)
    run.claim_iteration.return_value = 7
    ClearMLScoreLogger(run=run).log(item_name="LOSS", item=0.5)
    run.claim_iteration.assert_called_once_with(path=PATH, get_first=mocker.ANY)
    assert run.claim_iteration.call_args.kwargs["get_first"]() == expected_first
    run.log_score.assert_called_once_with(value=0.5, title=PATH, series="score", iteration=7)
