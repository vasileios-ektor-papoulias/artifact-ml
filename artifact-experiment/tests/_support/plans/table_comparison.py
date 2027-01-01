from artifact_experiment.table_comparison import (
    TableComparisonArrayCollectionType,
    TableComparisonArrayType,
    TableComparisonPlan,
    TableComparisonPlotCollectionType,
    TableComparisonPlotType,
    TableComparisonScoreCollectionType,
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
        return [TableComparisonScoreType.MEAN_JS_DISTANCE]

    @staticmethod
    def _get_plot_types() -> list[TableComparisonPlotType]:
        return [TableComparisonPlotType.MEAN_ALIGNMENT]

    @staticmethod
    def _get_score_collection_types() -> list[TableComparisonScoreCollectionType]:
        return [TableComparisonScoreCollectionType.JS_DISTANCE]

    @staticmethod
    def _get_array_collection_types() -> list[TableComparisonArrayCollectionType]:
        return [TableComparisonArrayCollectionType.MEAN_JUXTAPOSITION]
