from artifact_torch.multiclass_classification import (
    MulticlassClassificationArrayCollectionType,
    MulticlassClassificationArrayType,
    MulticlassClassificationPlan,
    MulticlassClassificationPlotCollections,
    MulticlassClassificationPlotCollectionType,
    MulticlassClassificationPlots,
    MulticlassClassificationPlotType,
    MulticlassClassificationScoreCollections,
    MulticlassClassificationScoreCollectionType,
    MulticlassClassificationScores,
    MulticlassClassificationScoreType,
)


class ChestPainPlan(MulticlassClassificationPlan):
    @staticmethod
    def _get_score_types() -> list[MulticlassClassificationScoreType]:
        return [
            MulticlassClassificationScores.ACCURACY,
            MulticlassClassificationScores.BALANCED_ACCURACY,
            MulticlassClassificationScores.F1,
            MulticlassClassificationScores.ROC_AUC,
            MulticlassClassificationScores.LOG_LOSS,
        ]

    @staticmethod
    def _get_array_types() -> list[MulticlassClassificationArrayType]:
        return []

    @staticmethod
    def _get_plot_types() -> list[MulticlassClassificationPlotType]:
        return [MulticlassClassificationPlots.GROUND_TRUTH_PROB_PDF]

    @staticmethod
    def _get_score_collection_types() -> list[MulticlassClassificationScoreCollectionType]:
        return [MulticlassClassificationScoreCollections.RECALL_BY_CLASS]

    @staticmethod
    def _get_array_collection_types() -> list[MulticlassClassificationArrayCollectionType]:
        return []

    @staticmethod
    def _get_plot_collection_types() -> list[MulticlassClassificationPlotCollectionType]:
        return [
            MulticlassClassificationPlotCollections.CONFUSION_MATRIX_PLOTS,
            MulticlassClassificationPlotCollections.ROC_CURVES,
        ]
