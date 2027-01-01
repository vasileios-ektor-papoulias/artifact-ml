import time
from typing import Any

from artifact_core.typing import (
    Array,
    ArrayCollection,
    Plot,
    PlotCollection,
    Score,
    ScoreCollection,
)
from artifact_experiment._base.primitives.file import File
from artifact_experiment._base.tracking.background.item import TrackingQueueItem
from artifact_experiment._base.tracking.background.temp_dir import TrackingTempDir
from artifact_experiment._base.tracking.background.worker import TrackingWorker
from artifact_experiment._base.typing.tracking_data import TrackingData
from artifact_experiment._utils.concurrency.typed_queue import TypedQueue


class RecordingWorker(TrackingWorker):
    def __init__(
        self,
        queue: TypedQueue[TrackingQueueItem[TrackingData]],
        temp_dir: TrackingTempDir,
        seconds_per_item: float = 0.0,
        failing_name: str | None = None,
    ):
        super().__init__(queue=queue, temp_dir=temp_dir)
        self._seconds_per_item = seconds_per_item
        self._failing_name = failing_name
        self.records: list[tuple[str, str, Any]] = []

    def _log_score(self, name: str, value: Score):
        self._record(kind="score", name=name, value=value)

    def _log_array(self, name: str, value: Array):
        self._record(kind="array", name=name, value=value)

    def _log_plot(self, name: str, value: Plot):
        self._record(kind="plot", name=name, value=value)

    def _log_score_collection(self, name: str, value: ScoreCollection):
        self._record(kind="score_collection", name=name, value=value)

    def _log_array_collection(self, name: str, value: ArrayCollection):
        self._record(kind="array_collection", name=name, value=value)

    def _log_plot_collection(self, name: str, value: PlotCollection):
        self._record(kind="plot_collection", name=name, value=value)

    def _log_file(self, name: str, value: File):
        self._record(kind="file", name=name, value=value)

    def _record(self, kind: str, name: str, value: Any):
        time.sleep(self._seconds_per_item)
        if name == self._failing_name:
            raise OSError("disk full")
        self.records.append((kind, name, value))
