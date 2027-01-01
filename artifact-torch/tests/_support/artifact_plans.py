from artifact_torch.binary_classification import (
    BinaryClassificationArrayCollectionType,
    BinaryClassificationArrayType,
    BinaryClassificationPlan,
    BinaryClassificationPlotCollectionType,
    BinaryClassificationPlotType,
    BinaryClassificationScoreCollectionType,
    BinaryClassificationScoreType,
)
from artifact_torch.table_comparison import (
    TableComparisonArrayCollectionType,
    TableComparisonArrayType,
    TableComparisonPlan,
    TableComparisonPlotCollectionType,
    TableComparisonPlotType,
    TableComparisonScoreCollectionType,
    TableComparisonScoreType,
)


class MeanJuxtapositionPlan(TableComparisonPlan):
    @staticmethod
    def _get_score_types() -> list[TableComparisonScoreType]:
        return [TableComparisonScoreType.MEAN_JS_DISTANCE]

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
        return [TableComparisonArrayCollectionType.MEAN_JUXTAPOSITION]

    @staticmethod
    def _get_plot_collection_types() -> list[TableComparisonPlotCollectionType]:
        return []


class AccuracyPlan(BinaryClassificationPlan):
    @staticmethod
    def _get_score_types() -> list[BinaryClassificationScoreType]:
        return [BinaryClassificationScoreType.ACCURACY]

    @staticmethod
    def _get_array_types() -> list[BinaryClassificationArrayType]:
        return [BinaryClassificationArrayType.CONFUSION_MATRIX]

    @staticmethod
    def _get_plot_types() -> list[BinaryClassificationPlotType]:
        return []

    @staticmethod
    def _get_score_collection_types() -> list[BinaryClassificationScoreCollectionType]:
        return []

    @staticmethod
    def _get_array_collection_types() -> list[BinaryClassificationArrayCollectionType]:
        return []

    @staticmethod
    def _get_plot_collection_types() -> list[BinaryClassificationPlotCollectionType]:
        return []
