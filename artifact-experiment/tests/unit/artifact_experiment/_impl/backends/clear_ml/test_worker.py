from pathlib import Path

import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._base.tracking.backend.logger import BackendLogger
from artifact_experiment._base.tracking.background.queue import TrackingQueue
from artifact_experiment._impl.backends.clear_ml.adapter import ClearMLRunAdapter
from artifact_experiment._impl.backends.clear_ml.loggers.array_collections import (
    ClearMLArrayCollectionLogger,
)
from artifact_experiment._impl.backends.clear_ml.loggers.arrays import ClearMLArrayLogger
from artifact_experiment._impl.backends.clear_ml.loggers.files import ClearMLFileLogger
from artifact_experiment._impl.backends.clear_ml.loggers.plot_collections import (
    ClearMLPlotCollectionLogger,
)
from artifact_experiment._impl.backends.clear_ml.loggers.plots import ClearMLPlotLogger
from artifact_experiment._impl.backends.clear_ml.loggers.score_collections import (
    ClearMLScoreCollectionLogger,
)
from artifact_experiment._impl.backends.clear_ml.loggers.scores import ClearMLScoreLogger
from artifact_experiment._impl.backends.clear_ml.worker import ClearMLLoggingWorker
from pytest_mock import MockerFixture

from tests._support.tracking.results import RESULTS


@pytest.mark.parametrize(
    "result, logger_class",
    [
        ("score", ClearMLScoreLogger),
        ("array", ClearMLArrayLogger),
        ("plot", ClearMLPlotLogger),
        ("score_collection", ClearMLScoreCollectionLogger),
        ("array_collection", ClearMLArrayCollectionLogger),
        ("plot_collection", ClearMLPlotCollectionLogger),
    ],
)
def test_start_valid(mocker: MockerFixture, result: str, logger_class: type[BackendLogger]) -> None:
    log = mocker.patch.object(target=logger_class, attribute="log")
    tracking_queue = TrackingQueue.build()
    worker = ClearMLLoggingWorker.build(
        run=mocker.Mock(spec_set=ClearMLRunAdapter),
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
    log = mocker.patch.object(target=ClearMLFileLogger, attribute="log")
    tracking_queue = TrackingQueue.build()
    worker = ClearMLLoggingWorker.build(
        run=mocker.Mock(spec_set=ClearMLRunAdapter),
        queue=tracking_queue.queue,
        temp_dir=tracking_queue.temp_dir,
    )
    worker.start()
    tracking_queue.put_file(name="MODEL", value=File(path_source=str(source_path)))
    worker.stop()
    log.assert_called_once()
    assert log.call_args.kwargs["item_name"] == "MODEL"
