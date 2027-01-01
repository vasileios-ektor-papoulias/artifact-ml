import os

from artifact_experiment._impl.backends.neptune.adapter import NeptuneRunAdapter
from artifact_experiment._impl.backends.neptune.loggers.plots import NeptunePlotLogger
from pytest_mock import MockerFixture

from tests._support.tracking.results import PLOT


def test_log_valid(mocker: MockerFixture) -> None:
    run = mocker.Mock(spec_set=NeptuneRunAdapter)
    NeptunePlotLogger(run=run).log(item_name="RESULT", item=PLOT)
    run.log.assert_called_once_with(
        artifact_path=os.path.join("artifacts", "plots", "RESULT"), artifact=PLOT
    )
