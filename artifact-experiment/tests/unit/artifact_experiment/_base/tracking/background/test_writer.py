from pathlib import Path

import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._base.tracking.background.item import (
    ArrayCollectionQueueItem,
    ArrayQueueItem,
    FileQueueItem,
    PlotCollectionQueueItem,
    PlotQueueItem,
    ScoreCollectionQueueItem,
    ScoreQueueItem,
    TrackingQueueItem,
)
from artifact_experiment._base.tracking.background.temp_dir import TrackingTempDir
from artifact_experiment._base.tracking.background.writer import (
    ArrayCollectionWriter,
    ArrayWriter,
    FileWriter,
    PlotCollectionWriter,
    PlotWriter,
    ScoreCollectionWriter,
    ScoreWriter,
    TrackingQueueWriter,
)
from artifact_experiment._base.typing.tracking_data import TrackingData
from artifact_experiment._utils.concurrency.typed_queue import TypedQueue
from pytest_mock import MockerFixture

from tests._support.tracking.results import RESULTS


@pytest.mark.parametrize(
    "writer_class, result, item_class",
    [
        (ScoreWriter, "score", ScoreQueueItem),
        (ArrayWriter, "array", ArrayQueueItem),
        (PlotWriter, "plot", PlotQueueItem),
        (ScoreCollectionWriter, "score_collection", ScoreCollectionQueueItem),
        (ArrayCollectionWriter, "array_collection", ArrayCollectionQueueItem),
        (PlotCollectionWriter, "plot_collection", PlotCollectionQueueItem),
    ],
)
def test_write_valid(
    writer_class: type[TrackingQueueWriter[TrackingData]],
    result: str,
    item_class: type[TrackingQueueItem[TrackingData]],
) -> None:
    queue = TypedQueue[TrackingQueueItem[TrackingData]]()
    writer_class(queue=queue).write(name="RESULT", value=RESULTS[result])
    assert queue.qsize() == 1
    item = queue.get()
    assert type(item) is item_class
    assert item.name == "RESULT"
    assert item.value is RESULTS[result]


def test_write_valid_file(mocker: MockerFixture) -> None:
    queue = TypedQueue[TrackingQueueItem[TrackingData]]()
    temp_dir = mocker.Mock(spec_set=TrackingTempDir)
    temp_dir.copy_file.return_value = Path("temp") / "model_copy.pt"
    writer = FileWriter(queue=queue, temp_dir=temp_dir)
    writer.write(name="MODEL", value=File(path_source="model.pt"))
    temp_dir.copy_file.assert_called_once_with("model.pt")
    assert queue.qsize() == 1
    assert queue.get() == FileQueueItem(name="MODEL", value=File(path_source="temp/model_copy.pt"))
