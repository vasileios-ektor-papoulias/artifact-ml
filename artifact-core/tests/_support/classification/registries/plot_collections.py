from typing import Any

from artifact_core._base.typing.artifact_result import PlotCollection

from tests._support.classification.registries.base import DummyClassificationRegistry


class DummyClassificationPlotCollectionRegistry(DummyClassificationRegistry[PlotCollection]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
