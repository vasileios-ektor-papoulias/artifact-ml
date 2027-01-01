from artifact_core.typing import Score
from artifact_experiment._base.components.callbacks.cache import CacheCallback
from artifact_experiment._base.components.callbacks.export import ExportCallback
from artifact_experiment._base.components.callbacks.metadata import MetadataExportCallback
from artifact_experiment._base.components.callbacks.tracking import TrackingCallback
from artifact_experiment._base.components.resources.cache import CacheCallbackResources
from artifact_experiment._base.components.resources.export import ExportCallbackResources
from artifact_experiment._base.components.resources.tracking import TrackingCallbackResources
from artifact_experiment._base.tracking.background.writer import TrackingQueueWriter


class CountingCacheCallback(CacheCallback[CacheCallbackResources, Score]):
    def __init__(self, base_key: str):
        super().__init__(base_key=base_key)
        self._count = 0

    def _compute(self, resources: CacheCallbackResources) -> Score:
        self._count += 1
        return float(self._count)


class FailingCacheCallback(CacheCallback[CacheCallbackResources, Score]):
    def _compute(self, resources: CacheCallbackResources) -> Score:
        raise ArithmeticError


class ConstantTrackingCallback(TrackingCallback[TrackingCallbackResources, Score]):
    def __init__(
        self, base_key: str, value: Score, writer: TrackingQueueWriter[Score] | None = None
    ):
        super().__init__(base_key=base_key, writer=writer)
        self._constant = value

    def _compute(self, resources: TrackingCallbackResources) -> Score:
        return self._constant


class TextExportCallback(ExportCallback[ExportCallbackResources[str]]):
    @classmethod
    def _get_export_name(cls) -> str:
        return "TEXT"

    @classmethod
    def _get_extension(cls) -> str:
        return "txt"

    @classmethod
    def _save_local(cls, resources: ExportCallbackResources[str], filepath: str) -> str:
        with open(filepath, "w") as f:
            f.write(resources.export_data)
        return filepath


class SettingsExportCallback(MetadataExportCallback):
    @classmethod
    def _get_metadata_name(cls) -> str:
        return "SETTINGS"
