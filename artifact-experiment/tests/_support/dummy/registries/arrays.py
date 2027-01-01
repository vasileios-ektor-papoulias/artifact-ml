from typing import Any

from artifact_core.typing import Array

from tests._support.dummy.registries.base import DummyArtifactRegistry


class DummyArrayRegistry(DummyArtifactRegistry[Array]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
