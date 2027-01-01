from typing import Any

from artifact_core._base.typing.artifact_result import ScoreCollection

from tests._support.classification.registries.base import DummyClassificationRegistry
from tests._support.classification.types.score_collections import (
    DummyClassificationScoreCollectionType,
)


class DummyClassificationScoreCollectionRegistry(
    DummyClassificationRegistry[DummyClassificationScoreCollectionType, ScoreCollection]
):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
