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
    "raw_store_data, expected_iteration",
    [
        ({}, 0),
        (
            {
                PATH: {
                    "first": {"x": [0.0], "y": [1.0]},
                    "second": {"x": [0.0, 1.0], "y": [1.0, 2.0]},
                }
            },
            2,
        ),
    ],
)
def test_log_valid(
    mocker: MockerFixture,
    raw_store_data: dict[str, dict[str, dict[str, list[float]]]],
    expected_iteration: int,
) -> None:
    run = mocker.Mock(spec_set=ClearMLRunAdapter)
    run.get_exported_scores.return_value = ClearMLScoreStore.build(raw_store_data=raw_store_data)
    ClearMLScoreCollectionLogger(run=run).log(
        item_name="LOSSES", item={"first": 0.5, "second": 0.25}
    )
    assert run.log_score.call_args_list == [
        mocker.call(value=0.5, title=PATH, series="first", iteration=expected_iteration),
        mocker.call(value=0.25, title=PATH, series="second", iteration=expected_iteration),
    ]
