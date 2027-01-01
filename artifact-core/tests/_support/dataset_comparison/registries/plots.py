from typing import Any

from artifact_core._base.typing.artifact_result import Plot

from tests._support.dataset_comparison.registries.base import DummyDatasetComparisonRegistry
from tests._support.dataset_comparison.types.plots import DummyDatasetComparisonPlotType


class DummyDatasetComparisonPlotRegistry(
    DummyDatasetComparisonRegistry[DummyDatasetComparisonPlotType, Plot]
):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
