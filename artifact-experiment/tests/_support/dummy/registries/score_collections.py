from typing import Any

from artifact_core.typing import ScoreCollection

from tests._support.dummy.registries.base import DummyArtifactRegistry
from tests._support.dummy.types.score_collections import DummyScoreCollectionType


class DummyScoreCollectionRegistry(
    DummyArtifactRegistry[DummyScoreCollectionType, ScoreCollection]
):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
