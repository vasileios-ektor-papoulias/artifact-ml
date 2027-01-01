from artifact_core._domains.dataset_comparison.engine import DatasetComparisonEngine

from tests._support.dataset_comparison.registries.array_collections import (
    DummyDatasetComparisonArrayCollectionRegistry,
)
from tests._support.dataset_comparison.registries.arrays import DummyDatasetComparisonArrayRegistry
from tests._support.dataset_comparison.registries.plot_collections import (
    DummyDatasetComparisonPlotCollectionRegistry,
)
from tests._support.dataset_comparison.registries.plots import DummyDatasetComparisonPlotRegistry
from tests._support.dataset_comparison.registries.score_collections import (
    DummyDatasetComparisonScoreCollectionRegistry,
)
from tests._support.dataset_comparison.registries.scores import DummyDatasetComparisonScoreRegistry
from tests._support.dataset_comparison.resource_spec import DummyDatasetSpec
from tests._support.dataset_comparison.resources import DummyDataset


class DummyDatasetComparisonEngine(DatasetComparisonEngine[DummyDataset, DummyDatasetSpec]):
    @classmethod
    def _get_score_registry(cls) -> type[DummyDatasetComparisonScoreRegistry]:
        return DummyDatasetComparisonScoreRegistry

    @classmethod
    def _get_array_registry(cls) -> type[DummyDatasetComparisonArrayRegistry]:
        return DummyDatasetComparisonArrayRegistry

    @classmethod
    def _get_plot_registry(cls) -> type[DummyDatasetComparisonPlotRegistry]:
        return DummyDatasetComparisonPlotRegistry

    @classmethod
    def _get_score_collection_registry(cls) -> type[DummyDatasetComparisonScoreCollectionRegistry]:
        return DummyDatasetComparisonScoreCollectionRegistry

    @classmethod
    def _get_array_collection_registry(cls) -> type[DummyDatasetComparisonArrayCollectionRegistry]:
        return DummyDatasetComparisonArrayCollectionRegistry

    @classmethod
    def _get_plot_collection_registry(cls) -> type[DummyDatasetComparisonPlotCollectionRegistry]:
        return DummyDatasetComparisonPlotCollectionRegistry
