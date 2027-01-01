from typing import Any

from artifact_core._base.typing.artifact_result import Array

from tests._support.dataset_comparison.registries.base import DummyDatasetComparisonRegistry
from tests._support.dataset_comparison.types.arrays import DummyDatasetComparisonArrayType


class DummyDatasetComparisonArrayRegistry(
    DummyDatasetComparisonRegistry[DummyDatasetComparisonArrayType, Array]
):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
