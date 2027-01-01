from typing import Any

from artifact_core._base.typing.artifact_result import Score

from tests._support.dataset_comparison.registries.base import DummyDatasetComparisonRegistry


class DummyDatasetComparisonScoreRegistry(DummyDatasetComparisonRegistry[Score]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {
            "DUMMY_SCORE": {"adjust_scale": True},
        }
