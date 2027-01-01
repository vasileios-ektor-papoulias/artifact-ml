from typing import Any

from artifact_core.typing import Plot

from tests._support.dummy.registries.base import DummyArtifactRegistry


class DummyPlotRegistry(DummyArtifactRegistry[Plot]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
