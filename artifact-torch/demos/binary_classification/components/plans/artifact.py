from artifact_torch.binary_classification import (
    BinaryClassificationArrayCollectionType,
    BinaryClassificationArrayType,
    BinaryClassificationPlan,
    BinaryClassificationPlotCollections,
    BinaryClassificationPlotCollectionType,
    BinaryClassificationPlots,
    BinaryClassificationPlotType,
    BinaryClassificationScoreCollections,
    BinaryClassificationScoreCollectionType,
    BinaryClassificationScores,
    BinaryClassificationScoreType,
)


class DemoBinaryClassificationPlan(BinaryClassificationPlan):
    @staticmethod
    def _get_score_types() -> list[BinaryClassificationScoreType]:
        return [
            BinaryClassificationScores.PRECISION,
            BinaryClassificationScores.RECALL,
            BinaryClassificationScores.ROC_AUC,
            BinaryClassificationScores.PR_AUC,
        ]

    @staticmethod
    def _get_array_types() -> list[BinaryClassificationArrayType]:
        return []

    @staticmethod
    def _get_plot_types() -> list[BinaryClassificationPlotType]:
        return [
            BinaryClassificationPlots.SCORE_PDF,
            BinaryClassificationPlots.GROUND_TRUTH_PROB_PDF,
        ]

    @staticmethod
    def _get_score_collection_types() -> list[BinaryClassificationScoreCollectionType]:
        return [
            BinaryClassificationScoreCollections.SCORE_MEANS,
            BinaryClassificationScoreCollections.SCORE_STDS,
            BinaryClassificationScoreCollections.SCORE_STATS,
        ]

    @staticmethod
    def _get_array_collection_types() -> list[BinaryClassificationArrayCollectionType]:
        return []

    @staticmethod
    def _get_plot_collection_types() -> list[BinaryClassificationPlotCollectionType]:
        return [
            BinaryClassificationPlotCollections.THRESHOLD_VARIATION_CURVES,
            BinaryClassificationPlotCollections.CONFUSION_MATRIX_PLOTS,
        ]
