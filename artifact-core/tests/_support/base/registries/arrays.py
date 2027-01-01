from typing import Any

from artifact_core._base.typing.artifact_result import Array

from tests._support.base.registries.base import DummyArtifactRegistry
from tests._support.base.types.arrays import DummyArrayType


class DummyArrayRegistry(DummyArtifactRegistry[DummyArrayType, Array]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
