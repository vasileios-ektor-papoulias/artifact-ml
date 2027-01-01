from typing import Any

from artifact_core.typing import ArrayCollection

from tests._support.dummy.registries.base import DummyArtifactRegistry


class DummyArrayCollectionRegistry(DummyArtifactRegistry[ArrayCollection]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
