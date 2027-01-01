from pathlib import Path

import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._base.tracking.backend.logger import BackendLogger
from artifact_experiment._base.tracking.background.queue import TrackingQueue
from artifact_experiment._impl.backends.filesystem.adapter import FilesystemRunAdapter
from artifact_experiment._impl.backends.filesystem.loggers.array_collections import (
    FilesystemArrayCollectionLogger,
)
from artifact_experiment._impl.backends.filesystem.loggers.arrays import FilesystemArrayLogger
from artifact_experiment._impl.backends.filesystem.loggers.files import FilesystemFileLogger
from artifact_experiment._impl.backends.filesystem.loggers.plot_collections import (
    FilesystemPlotCollectionLogger,
)
from artifact_experiment._impl.backends.filesystem.loggers.plots import FilesystemPlotLogger
from artifact_experiment._impl.backends.filesystem.loggers.score_collections import (
    FilesystemScoreCollectionLogger,
)
from artifact_experiment._impl.backends.filesystem.loggers.scores import FilesystemScoreLogger
from artifact_experiment._impl.backends.filesystem.worker import FilesystemLoggingWorker
from pytest_mock import MockerFixture

from tests._support.tracking.results import RESULTS


@pytest.mark.parametrize(
    "result, logger_class",
    [
        ("score", FilesystemScoreLogger),
        ("array", FilesystemArrayLogger),
        ("plot", FilesystemPlotLogger),
        ("score_collection", FilesystemScoreCollectionLogger),
        ("array_collection", FilesystemArrayCollectionLogger),
        ("plot_collection", FilesystemPlotCollectionLogger),
    ],
)
def test_start_valid(mocker: MockerFixture, result: str, logger_class: type[BackendLogger]) -> None:
    log = mocker.patch.object(target=logger_class, attribute="log")
    tracking_queue = TrackingQueue.build()
    worker = FilesystemLoggingWorker.build(
        run=mocker.Mock(spec_set=FilesystemRunAdapter),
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
    log = mocker.patch.object(target=FilesystemFileLogger, attribute="log")
    tracking_queue = TrackingQueue.build()
    worker = FilesystemLoggingWorker.build(
        run=mocker.Mock(spec_set=FilesystemRunAdapter),
        queue=tracking_queue.queue,
        temp_dir=tracking_queue.temp_dir,
    )
    worker.start()
    tracking_queue.put_file(name="MODEL", value=File(path_source=str(source_path)))
    worker.stop()
    log.assert_called_once()
    assert log.call_args.kwargs["item_name"] == "MODEL"
