import logging
from abc import ABC, abstractmethod
from threading import Thread

from artifact_core.typing import (
    Array,
    ArrayCollection,
    Plot,
    PlotCollection,
    Score,
    ScoreCollection,
)

from artifact_experiment._base.primitives.file import File
from artifact_experiment._base.tracking.background.item import (
    ArrayCollectionQueueItem,
    ArrayQueueItem,
    FileQueueItem,
    PlotCollectionQueueItem,
    PlotQueueItem,
    ScoreCollectionQueueItem,
    ScoreQueueItem,
    StopFlag,
    TrackingQueueItem,
)
from artifact_experiment._base.tracking.background.temp_dir import TrackingTempDir
from artifact_experiment._base.typing.tracking_data import TrackingData
from artifact_experiment._utils.concurrency.typed_queue import TypedQueue

_logger = logging.getLogger(__name__)


class TrackingWorker(ABC):
    def __init__(
        self, queue: TypedQueue[TrackingQueueItem[TrackingData]], temp_dir: TrackingTempDir
    ):
        self._queue = queue
        self._temp_dir = temp_dir
        self._thread: Thread | None = None

    @abstractmethod
    def _log_score(self, name: str, value: Score): ...

    @abstractmethod
    def _log_array(self, name: str, value: Array): ...

    @abstractmethod
    def _log_plot(self, name: str, value: Plot): ...

    @abstractmethod
    def _log_score_collection(self, name: str, value: ScoreCollection): ...

    @abstractmethod
    def _log_array_collection(self, name: str, value: ArrayCollection): ...

    @abstractmethod
    def _log_plot_collection(self, name: str, value: PlotCollection): ...

    @abstractmethod
    def _log_file(self, name: str, value: File): ...

    def start(self):
        if self._thread is None or not self._thread.is_alive():
            self._thread = Thread(target=self._start, daemon=True)
            self._thread.start()

    def stop(self):
        if self._thread is not None and self._thread.is_alive():
            self._queue.put(item=StopFlag())
            self._thread.join()
            self._temp_dir.cleanup()
            self._thread = None

    def _start(self):
        while True:
            queue_item: TrackingQueueItem[TrackingData] = self._queue.get()
            if isinstance(queue_item, StopFlag):
                break
            try:
                self._process_item(queue_item=queue_item)
            except Exception:
                _logger.exception("Writing %s failed", queue_item.name)

    def _process_item(self, queue_item: TrackingQueueItem[TrackingData]):
        if isinstance(queue_item, ScoreQueueItem):
            self._log_score(name=queue_item.name, value=queue_item.value)
        elif isinstance(queue_item, ArrayQueueItem):
            self._log_array(name=queue_item.name, value=queue_item.value)
        elif isinstance(queue_item, PlotQueueItem):
            self._log_plot(name=queue_item.name, value=queue_item.value)
        elif isinstance(queue_item, ScoreCollectionQueueItem):
            self._log_score_collection(name=queue_item.name, value=queue_item.value)
        elif isinstance(queue_item, ArrayCollectionQueueItem):
            self._log_array_collection(name=queue_item.name, value=queue_item.value)
        elif isinstance(queue_item, PlotCollectionQueueItem):
            self._log_plot_collection(name=queue_item.name, value=queue_item.value)
        elif isinstance(queue_item, FileQueueItem):
            self._log_file(name=queue_item.name, value=queue_item.value)
            self._temp_dir.remove_file(queue_item.value.path_source)
        else:
            raise TypeError(f"Unsupported queue item type: {type(queue_item).__name__}. ")
