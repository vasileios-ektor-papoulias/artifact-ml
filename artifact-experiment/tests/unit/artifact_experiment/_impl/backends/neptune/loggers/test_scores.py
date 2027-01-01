import os

from artifact_experiment._impl.backends.neptune.adapter import NeptuneRunAdapter
from artifact_experiment._impl.backends.neptune.loggers.scores import NeptuneScoreLogger
from pytest_mock import MockerFixture

from tests._support.tracking.results import SCORE


def test_log_valid(mocker: MockerFixture) -> None:
    run = mocker.Mock(spec_set=NeptuneRunAdapter)
    NeptuneScoreLogger(run=run).log(item_name="RESULT", item=SCORE)
    run.log.assert_called_once_with(
        artifact_path=os.path.join("artifacts", "scores", "RESULT"), artifact=SCORE
    )
