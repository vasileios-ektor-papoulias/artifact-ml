from artifact_experiment._base.tracking.backend.client import TrackingClient
from artifact_experiment._base.tracking.backend.worker import BackendLoggingWorker
from artifact_experiment._base.tracking.background.queue import TrackingQueue

from tests._support.tracking.adapter import DummyRunAdapter


class DummyTrackingClient(TrackingClient[DummyRunAdapter]):
    worker: BackendLoggingWorker[DummyRunAdapter]

    @staticmethod
    def _get_worker(
        run: DummyRunAdapter, tracking_queue: TrackingQueue
    ) -> BackendLoggingWorker[DummyRunAdapter]:
        return DummyTrackingClient.worker
