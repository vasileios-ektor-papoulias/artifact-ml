from dataclasses import dataclass

from artifact_experiment._base.tracking.background.queue import TrackingQueue
from artifact_experiment._base.tracking.background.writer import (
    ArrayCollectionWriter,
    ArrayWriter,
    FileWriter,
    PlotCollectionWriter,
    PlotWriter,
    ScoreCollectionWriter,
    ScoreWriter,
)


@dataclass(frozen=True)
class PlanBuildContext:
    tracking_queue: TrackingQueue | None

    @property
    def score_writer(self) -> ScoreWriter | None:
        return self.tracking_queue.score_writer if self.tracking_queue is not None else None

    @property
    def array_writer(self) -> ArrayWriter | None:
        return self.tracking_queue.array_writer if self.tracking_queue is not None else None

    @property
    def plot_writer(self) -> PlotWriter | None:
        return self.tracking_queue.plot_writer if self.tracking_queue is not None else None

    @property
    def score_collection_writer(self) -> ScoreCollectionWriter | None:
        return (
            self.tracking_queue.score_collection_writer if self.tracking_queue is not None else None
        )

    @property
    def array_collection_writer(self) -> ArrayCollectionWriter | None:
        return (
            self.tracking_queue.array_collection_writer if self.tracking_queue is not None else None
        )

    @property
    def plot_collection_writer(self) -> PlotCollectionWriter | None:
        return (
            self.tracking_queue.plot_collection_writer if self.tracking_queue is not None else None
        )

    @property
    def file_writer(self) -> FileWriter | None:
        return self.tracking_queue.file_writer if self.tracking_queue is not None else None
