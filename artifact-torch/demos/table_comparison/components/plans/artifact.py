from artifact_torch.table_comparison import (
    TableComparisonArrayCollections,
    TableComparisonArrayCollectionType,
    TableComparisonArrayType,
    TableComparisonPlan,
    TableComparisonPlotCollections,
    TableComparisonPlotCollectionType,
    TableComparisonPlots,
    TableComparisonPlotType,
    TableComparisonScoreCollections,
    TableComparisonScoreCollectionType,
    TableComparisonScores,
    TableComparisonScoreType,
)


class DemoTableComparisonPlan(TableComparisonPlan):
    @staticmethod
    def _get_score_types() -> list[TableComparisonScoreType]:
        return [
            TableComparisonScores.MEAN_JS_DISTANCE,
            TableComparisonScores.CORRELATION_DISTANCE,
        ]

    @staticmethod
    def _get_array_types() -> list[TableComparisonArrayType]:
        return []

    @staticmethod
    def _get_plot_types() -> list[TableComparisonPlotType]:
        return [
            TableComparisonPlots.PDF,
            TableComparisonPlots.CDF,
            TableComparisonPlots.DESCRIPTIVE_STATS_ALIGNMENT,
            TableComparisonPlots.PCA_JUXTAPOSITION,
            TableComparisonPlots.CORRELATION_HEATMAP_JUXTAPOSITION,
        ]

    @staticmethod
    def _get_score_collection_types() -> list[TableComparisonScoreCollectionType]:
        return [
            TableComparisonScoreCollections.JS_DISTANCE,
        ]

    @staticmethod
    def _get_array_collection_types() -> list[TableComparisonArrayCollectionType]:
        return [
            TableComparisonArrayCollections.MEAN_JUXTAPOSITION,
            TableComparisonArrayCollections.STD_JUXTAPOSITION,
            TableComparisonArrayCollections.MIN_JUXTAPOSITION,
            TableComparisonArrayCollections.MAX_JUXTAPOSITION,
        ]

    @staticmethod
    def _get_plot_collection_types() -> list[TableComparisonPlotCollectionType]:
        return [
            TableComparisonPlotCollections.PDF,
            TableComparisonPlotCollections.CDF,
        ]
