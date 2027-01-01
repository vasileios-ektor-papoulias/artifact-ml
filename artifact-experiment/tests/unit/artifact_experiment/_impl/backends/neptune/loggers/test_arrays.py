import os

from artifact_experiment._impl.backends.neptune.adapter import NeptuneRunAdapter
from artifact_experiment._impl.backends.neptune.loggers.arrays import NeptuneArrayLogger
from pytest_mock import MockerFixture

from tests._support.tracking.results import ARRAY


def test_log_valid(mocker: MockerFixture) -> None:
    run = mocker.Mock(spec_set=NeptuneRunAdapter)
    NeptuneArrayLogger(run=run).log(item_name="RESULT", item=ARRAY)
    run.log.assert_called_once_with(
        artifact_path=os.path.join("artifacts", "arrays", "RESULT"), artifact="[1.0, 2.0]"
    )
