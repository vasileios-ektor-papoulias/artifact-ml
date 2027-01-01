import os

from artifact_experiment._impl.backends.neptune.adapter import NeptuneRunAdapter
from artifact_experiment._impl.backends.neptune.loggers.array_collections import (
    NeptuneArrayCollectionLogger,
)
from pytest_mock import MockerFixture

from tests._support.tracking.results import ARRAY_COLLECTION


def test_log_valid(mocker: MockerFixture) -> None:
    run = mocker.Mock(spec_set=NeptuneRunAdapter)
    NeptuneArrayCollectionLogger(run=run).log(item_name="RESULT", item=ARRAY_COLLECTION)
    run.log.assert_called_once_with(
        artifact_path=os.path.join("artifacts", "array_collections", "RESULT"),
        artifact={"first": "[1.0]", "second": "[2.0, 3.0]"},
    )
