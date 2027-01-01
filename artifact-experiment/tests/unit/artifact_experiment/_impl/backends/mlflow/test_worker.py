from pathlib import Path

import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._base.tracking.backend.logger import BackendLogger
from artifact_experiment._base.tracking.background.queue import TrackingQueue
from artifact_experiment._impl.backends.mlflow.adapter import MlflowRunAdapter
from artifact_experiment._impl.backends.mlflow.loggers.array_collections import (
    MlflowArrayCollectionLogger,
)
from artifact_experiment._impl.backends.mlflow.loggers.arrays import MlflowArrayLogger
from artifact_experiment._impl.backends.mlflow.loggers.files import MlflowFileLogger
from artifact_experiment._impl.backends.mlflow.loggers.plot_collections import (
    MlflowPlotCollectionLogger,
)
from artifact_experiment._impl.backends.mlflow.loggers.plots import MlflowPlotLogger
from artifact_experiment._impl.backends.mlflow.loggers.score_collections import (
    MlflowScoreCollectionLogger,
)
from artifact_experiment._impl.backends.mlflow.loggers.scores import MlflowScoreLogger
from artifact_experiment._impl.backends.mlflow.worker import MlflowLoggingWorker
from pytest_mock import MockerFixture

from tests._support.tracking.results import RESULTS


@pytest.mark.parametrize(
    "result, logger_class",
    [
        ("score", MlflowScoreLogger),
        ("array", MlflowArrayLogger),
        ("plot", MlflowPlotLogger),
        ("score_collection", MlflowScoreCollectionLogger),
        ("array_collection", MlflowArrayCollectionLogger),
        ("plot_collection", MlflowPlotCollectionLogger),
    ],
)
def test_start_valid(mocker: MockerFixture, result: str, logger_class: type[BackendLogger]) -> None:
    log = mocker.patch.object(target=logger_class, attribute="log")
    tracking_queue = TrackingQueue.build()
    worker = MlflowLoggingWorker.build(
        run=mocker.Mock(spec_set=MlflowRunAdapter),
        queue=tracking_queue.queue,
        temp_dir=tracking_queue.temp_dir,
    )
    worker.start()
    getattr(tracking_queue, f"put_{result}")(name="RESULT", value=RESULTS[result])
    worker.stop()
    log.assert_called_once_with(item_name="RESULT", item=RESULTS[result])


def test_start_valid_file(mocker: MockerFixture, tmp_path: Path) -> None:
    source_path = tmp_path / "model.pt"
    source_path.touch()
    log = mocker.patch.object(target=MlflowFileLogger, attribute="log")
    tracking_queue = TrackingQueue.build()
    worker = MlflowLoggingWorker.build(
        run=mocker.Mock(spec_set=MlflowRunAdapter),
        queue=tracking_queue.queue,
        temp_dir=tracking_queue.temp_dir,
    )
    worker.start()
    tracking_queue.put_file(name="MODEL", value=File(path_source=str(source_path)))
    worker.stop()
    log.assert_called_once()
    assert log.call_args.kwargs["item_name"] == "MODEL"
