import threading
from pathlib import Path

import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._base.tracking.background.queue import TrackingQueue

from tests._support.tracking.results import ARRAY, RESULTS
from tests._support.tracking.worker import RecordingWorker


@pytest.mark.parametrize("result", RESULTS)
def test_start_valid(result: str) -> None:
    tracking_queue = TrackingQueue.build()
    worker = RecordingWorker(queue=tracking_queue.queue, temp_dir=tracking_queue.temp_dir)
    getattr(tracking_queue, f"put_{result}")(name="RESULT", value=RESULTS[result])
    worker.start()
    worker.stop()
    assert len(worker.records) == 1
    kind, name, value = worker.records[0]
    assert (kind, name) == (result, "RESULT")
    assert value is RESULTS[result]


def test_start_valid_file(tmp_path: Path) -> None:
    source_path = tmp_path / "model.pt"
    source_path.touch()
    tracking_queue = TrackingQueue.build()
    worker = RecordingWorker(queue=tracking_queue.queue, temp_dir=tracking_queue.temp_dir)
    worker.start()
    tracking_queue.put_file(name="MODEL", value=File(path_source=str(source_path)))
    worker.stop()
    assert len(worker.records) == 1
    kind, name, file = worker.records[0]
    assert (kind, name) == ("file", "MODEL")
    assert Path(file.path_source).name.startswith("model_")
    assert source_path.is_file()


def test_start_valid_twice() -> None:
    tracking_queue = TrackingQueue.build()
    worker = RecordingWorker(queue=tracking_queue.queue, temp_dir=tracking_queue.temp_dir)
    n_threads = threading.active_count()
    worker.start()
    worker.start()
    assert threading.active_count() == n_threads + 1
    worker.stop()
    assert threading.active_count() == n_threads


def test_start_valid_after_stop() -> None:
    tracking_queue = TrackingQueue.build()
    worker = RecordingWorker(queue=tracking_queue.queue, temp_dir=tracking_queue.temp_dir)
    for value in (1.0, 2.0):
        worker.start()
        tracking_queue.put_score(name="LOSS", value=value)
        worker.stop()
    assert worker.records == [("score", "LOSS", 1.0), ("score", "LOSS", 2.0)]


def test_stop_valid() -> None:
    tracking_queue = TrackingQueue.build()
    worker = RecordingWorker(
        queue=tracking_queue.queue, temp_dir=tracking_queue.temp_dir, seconds_per_item=0.002
    )
    worker.start()
    for step in range(50):
        tracking_queue.put_score(name="LOSS", value=float(step))
    worker.stop()
    assert worker.records == [("score", "LOSS", float(step)) for step in range(50)]
    assert tracking_queue.queue.empty()
    assert not tracking_queue.temp_dir.path.exists()
    worker.stop()


def test_stop_valid_before_start() -> None:
    tracking_queue = TrackingQueue.build()
    worker = RecordingWorker(queue=tracking_queue.queue, temp_dir=tracking_queue.temp_dir)
    worker.stop()
    assert tracking_queue.queue.empty()
    tracking_queue.temp_dir.cleanup()


def test_start_valid_after_failed_write(caplog: pytest.LogCaptureFixture) -> None:
    tracking_queue = TrackingQueue.build()
    worker = RecordingWorker(
        queue=tracking_queue.queue, temp_dir=tracking_queue.temp_dir, failing_name="WEIGHTS"
    )
    worker.start()
    tracking_queue.put_array(name="WEIGHTS", value=ARRAY)
    tracking_queue.put_score(name="LOSS", value=0.5)
    worker.stop()
    assert worker.records == [("score", "LOSS", 0.5)]
    assert "Writing WEIGHTS failed" in caplog.text
    assert "disk full" in caplog.text
