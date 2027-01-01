from typing import Any

from artifact_core._base.typing.artifact_result import ScoreCollection

from tests._support.dataset_comparison.registries.base import DummyDatasetComparisonRegistry


class DummyDatasetComparisonScoreCollectionRegistry(
    DummyDatasetComparisonRegistry[ScoreCollection]
):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
