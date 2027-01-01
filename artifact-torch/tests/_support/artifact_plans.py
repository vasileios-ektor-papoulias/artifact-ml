from artifact_torch.binary_classification import (
    BinaryClassificationArrayCollectionType,
    BinaryClassificationArrays,
    BinaryClassificationArrayType,
    BinaryClassificationPlan,
    BinaryClassificationPlotCollectionType,
    BinaryClassificationPlotType,
    BinaryClassificationScoreCollectionType,
    BinaryClassificationScores,
    BinaryClassificationScoreType,
)
from artifact_torch.multiclass_classification import (
    MulticlassClassificationArrayCollectionType,
    MulticlassClassificationArrays,
    MulticlassClassificationArrayType,
    MulticlassClassificationPlan,
    MulticlassClassificationPlotCollectionType,
    MulticlassClassificationPlotType,
    MulticlassClassificationScoreCollectionType,
    MulticlassClassificationScores,
    MulticlassClassificationScoreType,
)
from artifact_torch.regression import (
    RegressionArrayCollectionType,
    RegressionArrays,
    RegressionArrayType,
    RegressionPlan,
    RegressionPlotCollectionType,
    RegressionPlotType,
    RegressionScoreCollectionType,
    RegressionScores,
    RegressionScoreType,
)
from artifact_torch.table_comparison import (
    TableComparisonArrayCollections,
    TableComparisonArrayCollectionType,
    TableComparisonArrayType,
    TableComparisonPlan,
    TableComparisonPlotCollectionType,
    TableComparisonPlotType,
    TableComparisonScoreCollectionType,
    TableComparisonScores,
    TableComparisonScoreType,
)


class MeanJuxtapositionPlan(TableComparisonPlan):
    @staticmethod
    def _get_score_types() -> list[TableComparisonScoreType]:
        return [TableComparisonScores.MEAN_JS_DISTANCE]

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
        return [TableComparisonArrayCollections.MEAN_JUXTAPOSITION]

    @staticmethod
    def _get_plot_collection_types() -> list[TableComparisonPlotCollectionType]:
        return []


class AccuracyPlan(BinaryClassificationPlan):
    @staticmethod
    def _get_score_types() -> list[BinaryClassificationScoreType]:
        return [BinaryClassificationScores.ACCURACY]

    @staticmethod
    def _get_array_types() -> list[BinaryClassificationArrayType]:
        return [BinaryClassificationArrays.CONFUSION_MATRIX]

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


class MulticlassAccuracyPlan(MulticlassClassificationPlan):
    @staticmethod
    def _get_score_types() -> list[MulticlassClassificationScoreType]:
        return [MulticlassClassificationScores.ACCURACY]

    @staticmethod
    def _get_array_types() -> list[MulticlassClassificationArrayType]:
        return [MulticlassClassificationArrays.CONFUSION_MATRIX]

    @staticmethod
    def _get_plot_types() -> list[MulticlassClassificationPlotType]:
        return []

    @staticmethod
    def _get_score_collection_types() -> list[MulticlassClassificationScoreCollectionType]:
        return []

    @staticmethod
    def _get_array_collection_types() -> list[MulticlassClassificationArrayCollectionType]:
        return []

    @staticmethod
    def _get_plot_collection_types() -> list[MulticlassClassificationPlotCollectionType]:
        return []


class RegressionErrorPlan(RegressionPlan):
    @staticmethod
    def _get_score_types() -> list[RegressionScoreType]:
        return [RegressionScores.MAE]

    @staticmethod
    def _get_array_types() -> list[RegressionArrayType]:
        return [RegressionArrays.PREDICTED_VS_TRUE]

    @staticmethod
    def _get_plot_types() -> list[RegressionPlotType]:
        return []

    @staticmethod
    def _get_score_collection_types() -> list[RegressionScoreCollectionType]:
        return []

    @staticmethod
    def _get_array_collection_types() -> list[RegressionArrayCollectionType]:
        return []

    @staticmethod
    def _get_plot_collection_types() -> list[RegressionPlotCollectionType]:
        return []
