from typing import Any

from artifact_core._base.typing.artifact_result import ScoreCollection

from tests._support.base.registries.base import DummyArtifactRegistry
from tests._support.base.types.score_collections import DummyScoreCollectionType


class DummyScoreCollectionRegistry(
    DummyArtifactRegistry[DummyScoreCollectionType, ScoreCollection]
):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
