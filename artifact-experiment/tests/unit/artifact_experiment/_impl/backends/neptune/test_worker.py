from pathlib import Path

import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._base.tracking.backend.logger import BackendLogger
from artifact_experiment._base.tracking.background.queue import TrackingQueue
from artifact_experiment._impl.backends.neptune.adapter import NeptuneRunAdapter
from artifact_experiment._impl.backends.neptune.loggers.array_collections import (
    NeptuneArrayCollectionLogger,
)
from artifact_experiment._impl.backends.neptune.loggers.arrays import NeptuneArrayLogger
from artifact_experiment._impl.backends.neptune.loggers.files import NeptuneFileLogger
from artifact_experiment._impl.backends.neptune.loggers.plot_collections import (
    NeptunePlotCollectionLogger,
)
from artifact_experiment._impl.backends.neptune.loggers.plots import NeptunePlotLogger
from artifact_experiment._impl.backends.neptune.loggers.score_collections import (
    NeptuneScoreCollectionLogger,
)
from artifact_experiment._impl.backends.neptune.loggers.scores import NeptuneScoreLogger
from artifact_experiment._impl.backends.neptune.worker import NeptuneLoggingWorker
from pytest_mock import MockerFixture

from tests._support.tracking.results import RESULTS


@pytest.mark.parametrize(
    "result, logger_class",
    [
        ("score", NeptuneScoreLogger),
        ("array", NeptuneArrayLogger),
        ("plot", NeptunePlotLogger),
        ("score_collection", NeptuneScoreCollectionLogger),
        ("array_collection", NeptuneArrayCollectionLogger),
        ("plot_collection", NeptunePlotCollectionLogger),
    ],
)
def test_start_valid(mocker: MockerFixture, result: str, logger_class: type[BackendLogger]) -> None:
    log = mocker.patch.object(target=logger_class, attribute="log")
    tracking_queue = TrackingQueue.build()
    worker = NeptuneLoggingWorker.build(
        run=mocker.Mock(spec_set=NeptuneRunAdapter),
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
    log = mocker.patch.object(target=NeptuneFileLogger, attribute="log")
    tracking_queue = TrackingQueue.build()
    worker = NeptuneLoggingWorker.build(
        run=mocker.Mock(spec_set=NeptuneRunAdapter),
        queue=tracking_queue.queue,
        temp_dir=tracking_queue.temp_dir,
    )
    worker.start()
    tracking_queue.put_file(name="MODEL", value=File(path_source=str(source_path)))
    worker.stop()
    log.assert_called_once()
    assert log.call_args.kwargs["item_name"] == "MODEL"
