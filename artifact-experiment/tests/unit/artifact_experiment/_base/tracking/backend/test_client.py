import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._base.tracking.backend.worker import BackendLoggingWorker
from artifact_experiment._base.tracking.background.queue import TrackingQueue
from pytest_mock import MockerFixture, MockType

from tests._support.tracking.adapter import DummyRunAdapter
from tests._support.tracking.client import DummyTrackingClient
from tests._support.tracking.results import RESULTS


@pytest.fixture
def run(mocker: MockerFixture) -> MockType:
    return mocker.Mock(spec_set=DummyRunAdapter)


@pytest.fixture
def worker(mocker: MockerFixture) -> MockType:
    return mocker.Mock(spec_set=BackendLoggingWorker)


@pytest.fixture
def tracking_queue(mocker: MockerFixture) -> MockType:
    return mocker.Mock(spec_set=TrackingQueue)


def test_from_run_valid(mocker: MockerFixture, run: MockType, worker: MockType) -> None:
    mocker.patch.object(target=DummyTrackingClient, attribute="worker", new=worker, create=True)
    client = DummyTrackingClient.from_run(run=run)
    try:
        assert isinstance(client, DummyTrackingClient)
        assert client.run is run
        assert isinstance(client.queue, TrackingQueue)
        worker.start.assert_called_once_with()
    finally:
        client.queue.temp_dir.cleanup()


@pytest.mark.parametrize("result", RESULTS)
def test_log_valid(run: MockType, tracking_queue: MockType, worker: MockType, result: str) -> None:
    client = DummyTrackingClient(run=run, tracking_queue=tracking_queue, logger_worker=worker)
    getattr(client, f"log_{result}")(**{result: RESULTS[result]}, name="RESULT")
    getattr(tracking_queue, f"put_{result}").assert_called_once_with(
        name="RESULT", value=RESULTS[result]
    )


def test_log_file_valid(run: MockType, tracking_queue: MockType, worker: MockType) -> None:
    client = DummyTrackingClient(run=run, tracking_queue=tracking_queue, logger_worker=worker)
    client.log_file(path_source="model.pt", name="MODEL")
    tracking_queue.put_file.assert_called_once_with(
        name="MODEL", value=File(path_source="model.pt")
    )


@pytest.mark.parametrize("name", [*RESULTS, "file"])
def test_writer_valid(run: MockType, tracking_queue: MockType, worker: MockType, name: str) -> None:
    client = DummyTrackingClient(run=run, tracking_queue=tracking_queue, logger_worker=worker)
    assert getattr(client, f"{name}_writer") is getattr(tracking_queue, f"{name}_writer")


def test_stop_valid(
    mocker: MockerFixture, run: MockType, tracking_queue: MockType, worker: MockType
) -> None:
    client = DummyTrackingClient(run=run, tracking_queue=tracking_queue, logger_worker=worker)
    calls = mocker.Mock()
    calls.attach_mock(worker.stop, "stop_worker")
    calls.attach_mock(run.stop, "stop_run")
    client.stop()
    assert calls.mock_calls == [mocker.call.stop_worker(), mocker.call.stop_run()]
