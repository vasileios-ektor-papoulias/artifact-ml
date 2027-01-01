from typing import Any

from artifact_core._base.typing.artifact_result import PlotCollection

from tests._support.dataset_comparison.registries.base import DummyDatasetComparisonRegistry


class DummyDatasetComparisonPlotCollectionRegistry(DummyDatasetComparisonRegistry[PlotCollection]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}
