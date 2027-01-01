from typing import Any

from artifact_core._base.typing.artifact_result import ScoreCollection

from tests._support.dataset_comparison.registries.base import DummyDatasetComparisonRegistry
from tests._support.dataset_comparison.types.score_collections import (
    DummyDatasetComparisonScoreCollectionType,
)


class DummyDatasetComparisonScoreCollectionRegistry(
    DummyDatasetComparisonRegistry[DummyDatasetComparisonScoreCollectionType, ScoreCollection]
):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
