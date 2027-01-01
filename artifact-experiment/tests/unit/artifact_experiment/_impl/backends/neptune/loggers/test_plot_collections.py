import os

from artifact_experiment._impl.backends.neptune.adapter import NeptuneRunAdapter
from artifact_experiment._impl.backends.neptune.loggers.plot_collections import (
    NeptunePlotCollectionLogger,
)
from pytest_mock import MockerFixture

from tests._support.tracking.results import PLOT_COLLECTION


def test_log_valid(mocker: MockerFixture) -> None:
    run = mocker.Mock(spec_set=NeptuneRunAdapter)
    NeptunePlotCollectionLogger(run=run).log(item_name="RESULT", item=PLOT_COLLECTION)
    run.log.assert_called_once_with(
        artifact_path=os.path.join("artifacts", "plot_collections", "RESULT"),
        artifact=PLOT_COLLECTION,
    )
