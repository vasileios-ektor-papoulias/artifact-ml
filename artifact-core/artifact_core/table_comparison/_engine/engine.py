import pandas as pd

from artifact_core._base.typing.artifact_result import (
    Array,
    ArrayCollection,
    Plot,
    PlotCollection,
    Score,
    ScoreCollection,
)
from artifact_core._domains.dataset_comparison.engine import DatasetComparisonEngine
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol
from artifact_core.table_comparison._registries.array_collections import (
    TableComparisonArrayCollectionRegistry,
)
from artifact_core.table_comparison._registries.arrays import TableComparisonArrayRegistry
from artifact_core.table_comparison._registries.base import TableComparisonArtifactRegistry
from artifact_core.table_comparison._registries.plot_collections import (
    TableComparisonPlotCollectionRegistry,
)
from artifact_core.table_comparison._registries.plots import TableComparisonPlotRegistry
from artifact_core.table_comparison._registries.score_collections import (
    TableComparisonScoreCollectionRegistry,
)
from artifact_core.table_comparison._registries.scores import TableComparisonScoreRegistry


class TableComparisonEngine(DatasetComparisonEngine[pd.DataFrame, TabularDataSpecProtocol]):
    @classmethod
    def _get_score_registry(cls) -> type[TableComparisonArtifactRegistry[Score]]:
        return TableComparisonScoreRegistry

    @classmethod
    def _get_array_registry(cls) -> type[TableComparisonArtifactRegistry[Array]]:
        return TableComparisonArrayRegistry

    @classmethod
    def _get_plot_registry(cls) -> type[TableComparisonArtifactRegistry[Plot]]:
        return TableComparisonPlotRegistry

    @classmethod
    def _get_score_collection_registry(
        cls,
    ) -> type[TableComparisonArtifactRegistry[ScoreCollection]]:
        return TableComparisonScoreCollectionRegistry

    @classmethod
    def _get_array_collection_registry(
        cls,
    ) -> type[TableComparisonArtifactRegistry[ArrayCollection]]:
        return TableComparisonArrayCollectionRegistry

    @classmethod
    def _get_plot_collection_registry(cls) -> type[TableComparisonArtifactRegistry[PlotCollection]]:
        return TableComparisonPlotCollectionRegistry
