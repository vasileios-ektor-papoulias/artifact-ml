import os

import pytest
from artifact_experiment._impl.backends.clear_ml.adapter import ClearMLRunAdapter
from artifact_experiment._impl.backends.clear_ml.loggers.score_collections import (
    ClearMLScoreCollectionLogger,
)
from artifact_experiment._impl.backends.clear_ml.stores.scores import ClearMLScoreStore
from pytest_mock import MockerFixture

PATH = os.path.join("artifacts", "score_collections", "LOSSES")


@pytest.mark.parametrize(
    "raw_store_data, expected_first",
    [
        ({}, 0),
        (
            {
                PATH: {
                    "first": {"x": [0], "y": [1.0]},
                    "second": {"x": [0, 1], "y": [1.0, 2.0]},
                }
            },
            2,
        ),
        ({PATH: {"first": {"x": [0], "y": [1.0]}, "second": {"x": [1], "y": [2.0]}}}, 2),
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
    ClearMLScoreCollectionLogger(run=run).log(
        item_name="LOSSES", item={"first": 0.5, "second": 0.25}
    )
    run.claim_iteration.assert_called_once_with(path=PATH, get_first=mocker.ANY)
    assert run.claim_iteration.call_args.kwargs["get_first"]() == expected_first
    assert run.log_score.call_args_list == [
        mocker.call(value=value, title=PATH, series=series, iteration=7)
        for series, value in [("first", 0.5), ("second", 0.25)]
    ]
