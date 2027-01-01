from typing import Any

from artifact_core._base.typing.artifact_result import ArrayCollection

from tests._support.base.registries.base import DummyArtifactRegistry
from tests._support.base.types.array_collections import DummyArrayCollectionType


class DummyArrayCollectionRegistry(
    DummyArtifactRegistry[DummyArrayCollectionType, ArrayCollection]
):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
