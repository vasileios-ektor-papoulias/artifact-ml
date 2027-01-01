from artifact_core.table_comparison import (
    TableComparisonArrayCollectionType,
    TableComparisonArrayType,
    TableComparisonPlotCollectionType,
    TableComparisonPlotType,
    TableComparisonScoreCollectionType,
    TableComparisonScoreType,
)
from artifact_core.table_comparison.spi import (
    TableComparisonArrayCollectionRegistry,
    TableComparisonArrayRegistry,
    TableComparisonArtifactResources,
    TableComparisonPlotCollectionRegistry,
    TableComparisonPlotRegistry,
    TableComparisonScoreCollectionRegistry,
    TableComparisonScoreRegistry,
    TabularDataSpecProtocol,
)

from artifact_experiment._base.components.factories.artifact import ArtifactCallbackFactory


class TableComparisonCallbackFactory(
    ArtifactCallbackFactory[
        TableComparisonArtifactResources,
        TabularDataSpecProtocol,
        TableComparisonScoreType,
        TableComparisonArrayType,
        TableComparisonPlotType,
        TableComparisonScoreCollectionType,
        TableComparisonArrayCollectionType,
        TableComparisonPlotCollectionType,
    ]
):
    @staticmethod
    def _get_score_registry() -> type[TableComparisonScoreRegistry]:
        return TableComparisonScoreRegistry

    @staticmethod
    def _get_array_registry() -> type[TableComparisonArrayRegistry]:
        return TableComparisonArrayRegistry

    @staticmethod
    def _get_plot_registry() -> type[TableComparisonPlotRegistry]:
        return TableComparisonPlotRegistry

    @staticmethod
    def _get_score_collection_registry() -> type[TableComparisonScoreCollectionRegistry]:
        return TableComparisonScoreCollectionRegistry

    @staticmethod
    def _get_array_collection_registry() -> type[TableComparisonArrayCollectionRegistry]:
        return TableComparisonArrayCollectionRegistry

    @staticmethod
    def _get_plot_collection_registry() -> type[TableComparisonPlotCollectionRegistry]:
        return TableComparisonPlotCollectionRegistry
