from pathlib import Path

import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._base.tracking.backend.logger import BackendLogger
from artifact_experiment._base.tracking.background.queue import TrackingQueue
from artifact_experiment._impl.backends.in_memory.adapter import InMemoryRunAdapter
from artifact_experiment._impl.backends.in_memory.loggers.array_collections import (
    InMemoryArrayCollectionLogger,
)
from artifact_experiment._impl.backends.in_memory.loggers.arrays import InMemoryArrayLogger
from artifact_experiment._impl.backends.in_memory.loggers.files import InMemoryFileLogger
from artifact_experiment._impl.backends.in_memory.loggers.plot_collections import (
    InMemoryPlotCollectionLogger,
)
from artifact_experiment._impl.backends.in_memory.loggers.plots import InMemoryPlotLogger
from artifact_experiment._impl.backends.in_memory.loggers.score_collections import (
    InMemoryScoreCollectionLogger,
)
from artifact_experiment._impl.backends.in_memory.loggers.scores import InMemoryScoreLogger
from artifact_experiment._impl.backends.in_memory.worker import InMemoryLoggingWorker
from pytest_mock import MockerFixture

from tests._support.tracking.results import RESULTS


@pytest.mark.parametrize(
    "result, logger_class",
    [
        ("score", InMemoryScoreLogger),
        ("array", InMemoryArrayLogger),
        ("plot", InMemoryPlotLogger),
        ("score_collection", InMemoryScoreCollectionLogger),
        ("array_collection", InMemoryArrayCollectionLogger),
        ("plot_collection", InMemoryPlotCollectionLogger),
    ],
)
def test_start_valid(mocker: MockerFixture, result: str, logger_class: type[BackendLogger]) -> None:
    log = mocker.patch.object(target=logger_class, attribute="log")
    tracking_queue = TrackingQueue.build()
    worker = InMemoryLoggingWorker.build(
        run=mocker.Mock(spec_set=InMemoryRunAdapter),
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
    log = mocker.patch.object(target=InMemoryFileLogger, attribute="log")
    tracking_queue = TrackingQueue.build()
    worker = InMemoryLoggingWorker.build(
        run=mocker.Mock(spec_set=InMemoryRunAdapter),
        queue=tracking_queue.queue,
        temp_dir=tracking_queue.temp_dir,
    )
    worker.start()
    tracking_queue.put_file(name="MODEL", value=File(path_source=str(source_path)))
    worker.stop()
    log.assert_called_once()
    assert log.call_args.kwargs["item_name"] == "MODEL"
