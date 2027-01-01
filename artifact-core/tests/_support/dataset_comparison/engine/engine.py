from tests._support.dataset_comparison.engine.base import DummyDatasetComparisonEngineBase
from tests._support.dataset_comparison.registries.array_collections import (
    DummyDatasetComparisonArrayCollectionRegistry,
)
from tests._support.dataset_comparison.registries.arrays import (
    DummyDatasetComparisonArrayRegistry,
)
from tests._support.dataset_comparison.registries.plot_collections import (
    DummyDatasetComparisonPlotCollectionRegistry,
)
from tests._support.dataset_comparison.registries.plots import (
    DummyDatasetComparisonPlotRegistry,
)
from tests._support.dataset_comparison.registries.score_collections import (
    DummyDatasetComparisonScoreCollectionRegistry,
)
from tests._support.dataset_comparison.registries.scores import (
    DummyDatasetComparisonScoreRegistry,
)
from tests._support.dataset_comparison.types.array_collections import (
    DummyDatasetComparisonArrayCollectionType,
)
from tests._support.dataset_comparison.types.arrays import DummyDatasetComparisonArrayType
from tests._support.dataset_comparison.types.plot_collections import (
    DummyDatasetComparisonPlotCollectionType,
)
from tests._support.dataset_comparison.types.plots import DummyDatasetComparisonPlotType
from tests._support.dataset_comparison.types.score_collections import (
    DummyDatasetComparisonScoreCollectionType,
)
from tests._support.dataset_comparison.types.scores import DummyDatasetComparisonScoreType


class DummyDatasetComparisonEngine(
    DummyDatasetComparisonEngineBase[
        DummyDatasetComparisonScoreType,
        DummyDatasetComparisonArrayType,
        DummyDatasetComparisonPlotType,
        DummyDatasetComparisonScoreCollectionType,
        DummyDatasetComparisonArrayCollectionType,
        DummyDatasetComparisonPlotCollectionType,
    ]
):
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
