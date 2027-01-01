from pathlib import Path

import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._base.tracking.background.item import FileQueueItem
from artifact_experiment._base.tracking.background.queue import TrackingQueue

from tests._support.tracking.results import RESULTS


@pytest.mark.parametrize("result", RESULTS)
@pytest.mark.parametrize("through_writer", [False, True])
def test_put_valid(result: str, through_writer: bool) -> None:
    tracking_queue = TrackingQueue.build()
    try:
        if through_writer:
            write = getattr(tracking_queue, f"{result}_writer").write
        else:
            write = getattr(tracking_queue, f"put_{result}")
        write(name="RESULT", value=RESULTS[result])
        assert tracking_queue.queue.qsize() == 1
        item = tracking_queue.queue.get()
        assert item.name == "RESULT"
        assert item.value is RESULTS[result]
    finally:
        tracking_queue.temp_dir.cleanup()


@pytest.mark.parametrize("through_writer", [False, True])
def test_put_file_valid(tmp_path: Path, through_writer: bool) -> None:
    source_path = tmp_path / "model.pt"
    source_path.write_text("weights")
    tracking_queue = TrackingQueue.build()
    try:
        write = tracking_queue.file_writer.write if through_writer else tracking_queue.put_file
        write(name="MODEL", value=File(path_source=str(source_path)))
        source_path.unlink()
        item = tracking_queue.queue.get()
        assert isinstance(item, FileQueueItem)
        copy = Path(item.value.path_source)
        assert copy.parent == tracking_queue.temp_dir.path
        assert copy.read_text() == "weights"
    finally:
        tracking_queue.temp_dir.cleanup()
