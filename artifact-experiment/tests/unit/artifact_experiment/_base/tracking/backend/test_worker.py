from collections.abc import Mapping
from pathlib import Path

import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._base.tracking.backend.logger import BackendLogger
from artifact_experiment._base.tracking.background.queue import TrackingQueue
from pytest_mock import MockerFixture, MockType

from tests._support.tracking.adapter import DummyRunAdapter
from tests._support.tracking.backend_worker import DummyBackendLoggingWorker
from tests._support.tracking.results import RESULTS


@pytest.fixture
def loggers(mocker: MockerFixture) -> Mapping[str, MockType]:
    loggers = {name: mocker.Mock(name=name, spec_set=BackendLogger) for name in [*RESULTS, "file"]}
    mocker.patch.object(
        target=DummyBackendLoggingWorker, attribute="loggers", new=loggers, create=True
    )
    return loggers


@pytest.mark.parametrize("result", RESULTS)
def test_start_valid(loggers: Mapping[str, MockType], result: str) -> None:
    tracking_queue = TrackingQueue.build()
    worker = DummyBackendLoggingWorker.build(
        run=DummyRunAdapter.build(experiment_id="experiment"),
        queue=tracking_queue.queue,
        temp_dir=tracking_queue.temp_dir,
    )
    worker.start()
    getattr(tracking_queue, f"put_{result}")(name="RESULT", value=RESULTS[result])
    worker.stop()
    for name, logger in loggers.items():
        if name == result:
            logger.log.assert_called_once_with(item_name="RESULT", item=RESULTS[result])
        else:
            logger.log.assert_not_called()


def test_start_valid_file(tmp_path: Path, loggers: Mapping[str, MockType]) -> None:
    source_path = tmp_path / "model.pt"
    source_path.touch()
    tracking_queue = TrackingQueue.build()
    worker = DummyBackendLoggingWorker.build(
        run=DummyRunAdapter.build(experiment_id="experiment"),
        queue=tracking_queue.queue,
        temp_dir=tracking_queue.temp_dir,
    )
    worker.start()
    tracking_queue.put_file(name="MODEL", value=File(path_source=str(source_path)))
    worker.stop()
    loggers["file"].log.assert_called_once()
    arguments = loggers["file"].log.call_args.kwargs
    assert arguments["item_name"] == "MODEL"
    assert Path(arguments["item"].path_source).name.startswith("model_")
