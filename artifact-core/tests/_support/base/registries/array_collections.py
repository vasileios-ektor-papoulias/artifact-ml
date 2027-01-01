from typing import Any

from artifact_core._base.typing.artifact_result import ArrayCollection

from tests._support.base.registries.base import DummyArtifactRegistry


class DummyArrayCollectionRegistry(DummyArtifactRegistry[ArrayCollection]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
