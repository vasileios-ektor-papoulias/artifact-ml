from typing import Any

from artifact_core._base.typing.artifact_result import PlotCollection

from tests._support.base.registries.base import DummyArtifactRegistry
from tests._support.base.types.plot_collections import DummyPlotCollectionType


class DummyPlotCollectionRegistry(DummyArtifactRegistry[DummyPlotCollectionType, PlotCollection]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
