from artifact_experiment.table_comparison import (
    TableComparisonArrayCollections,
    TableComparisonArrayCollectionType,
    TableComparisonArrayType,
    TableComparisonPlan,
    TableComparisonPlotCollectionType,
    TableComparisonPlots,
    TableComparisonPlotType,
    TableComparisonScoreCollections,
    TableComparisonScoreCollectionType,
    TableComparisonScores,
    TableComparisonScoreType,
)


class EmptyTableComparisonPlan(TableComparisonPlan):
    @staticmethod
    def _get_score_types() -> list[TableComparisonScoreType]:
        return []

    @staticmethod
    def _get_array_types() -> list[TableComparisonArrayType]:
        return []

    @staticmethod
    def _get_plot_types() -> list[TableComparisonPlotType]:
        return []

    @staticmethod
    def _get_score_collection_types() -> list[TableComparisonScoreCollectionType]:
        return []

    @staticmethod
    def _get_array_collection_types() -> list[TableComparisonArrayCollectionType]:
        return []

    @staticmethod
    def _get_plot_collection_types() -> list[TableComparisonPlotCollectionType]:
        return []


class FilledTableComparisonPlan(EmptyTableComparisonPlan):
    @staticmethod
    def _get_score_types() -> list[TableComparisonScoreType]:
        return [TableComparisonScores.MEAN_JS_DISTANCE]

    @staticmethod
    def _get_plot_types() -> list[TableComparisonPlotType]:
        return [TableComparisonPlots.MEAN_ALIGNMENT]

    @staticmethod
    def _get_score_collection_types() -> list[TableComparisonScoreCollectionType]:
        return [TableComparisonScoreCollections.JS_DISTANCE]

    @staticmethod
    def _get_array_collection_types() -> list[TableComparisonArrayCollectionType]:
        return [TableComparisonArrayCollections.MEAN_JUXTAPOSITION]
