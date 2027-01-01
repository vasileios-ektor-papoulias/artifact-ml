import os

from artifact_experiment._impl.backends.neptune.adapter import NeptuneRunAdapter
from artifact_experiment._impl.backends.neptune.loggers.score_collections import (
    NeptuneScoreCollectionLogger,
)
from pytest_mock import MockerFixture

from tests._support.tracking.results import SCORE_COLLECTION


def test_log_valid(mocker: MockerFixture) -> None:
    run = mocker.Mock(spec_set=NeptuneRunAdapter)
    NeptuneScoreCollectionLogger(run=run).log(item_name="RESULT", item=SCORE_COLLECTION)
    run.log.assert_called_once_with(
        artifact_path=os.path.join("artifacts", "score_collections", "RESULT"),
        artifact=SCORE_COLLECTION,
    )
