from typing import Any

from artifact_core._base.typing.artifact_result import PlotCollection

from tests._support.dataset_comparison.registries.base import DummyDatasetComparisonRegistry
from tests._support.dataset_comparison.types.plot_collections import (
    DummyDatasetComparisonPlotCollectionType,
)


class DummyDatasetComparisonPlotCollectionRegistry(
    DummyDatasetComparisonRegistry[DummyDatasetComparisonPlotCollectionType, PlotCollection]
):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
