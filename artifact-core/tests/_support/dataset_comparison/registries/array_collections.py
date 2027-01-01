from typing import Any

from artifact_core._base.typing.artifact_result import ArrayCollection

from tests._support.dataset_comparison.registries.base import DummyDatasetComparisonRegistry
from tests._support.dataset_comparison.types.array_collections import (
    DummyDatasetComparisonArrayCollectionType,
)


class DummyDatasetComparisonArrayCollectionRegistry(
    DummyDatasetComparisonRegistry[DummyDatasetComparisonArrayCollectionType, ArrayCollection]
):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
