from typing import Any

from artifact_core.typing import PlotCollection

from tests._support.dummy.registries.base import DummyArtifactRegistry


class DummyPlotCollectionRegistry(DummyArtifactRegistry[PlotCollection]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
