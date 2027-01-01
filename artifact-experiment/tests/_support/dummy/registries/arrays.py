from typing import Any

from artifact_core.typing import Array

from tests._support.dummy.registries.base import DummyArtifactRegistry
from tests._support.dummy.types.arrays import DummyArrayType


class DummyArrayRegistry(DummyArtifactRegistry[DummyArrayType, Array]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
