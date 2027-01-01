from collections.abc import Mapping
from typing import Any

from artifact_experiment._base.tracking.backend.logger import BackendLogger
from artifact_experiment._base.tracking.backend.worker import BackendLoggingWorker

from tests._support.tracking.adapter import DummyRunAdapter


class DummyBackendLoggingWorker(BackendLoggingWorker[DummyRunAdapter]):
    loggers: Mapping[str, BackendLogger[DummyRunAdapter, Any]]

    @staticmethod
    def _get_score_logger(run: DummyRunAdapter) -> BackendLogger[DummyRunAdapter, Any]:
        return DummyBackendLoggingWorker.loggers["score"]

    @staticmethod
    def _get_array_logger(run: DummyRunAdapter) -> BackendLogger[DummyRunAdapter, Any]:
        return DummyBackendLoggingWorker.loggers["array"]

    @staticmethod
    def _get_plot_logger(run: DummyRunAdapter) -> BackendLogger[DummyRunAdapter, Any]:
        return DummyBackendLoggingWorker.loggers["plot"]

    @staticmethod
    def _get_score_collection_logger(run: DummyRunAdapter) -> BackendLogger[DummyRunAdapter, Any]:
        return DummyBackendLoggingWorker.loggers["score_collection"]

    @staticmethod
    def _get_array_collection_logger(run: DummyRunAdapter) -> BackendLogger[DummyRunAdapter, Any]:
        return DummyBackendLoggingWorker.loggers["array_collection"]

    @staticmethod
    def _get_plot_collection_logger(run: DummyRunAdapter) -> BackendLogger[DummyRunAdapter, Any]:
        return DummyBackendLoggingWorker.loggers["plot_collection"]

    @staticmethod
    def _get_file_logger(run: DummyRunAdapter) -> BackendLogger[DummyRunAdapter, Any]:
        return DummyBackendLoggingWorker.loggers["file"]
