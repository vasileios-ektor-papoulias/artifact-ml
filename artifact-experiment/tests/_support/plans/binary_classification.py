from artifact_experiment.binary_classification import (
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


class EmptyBinaryClassificationPlan(BinaryClassificationPlan):
    @staticmethod
    def _get_score_types() -> list[BinaryClassificationScoreType]:
        return []

    @staticmethod
    def _get_array_types() -> list[BinaryClassificationArrayType]:
        return []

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


class FilledBinaryClassificationPlan(EmptyBinaryClassificationPlan):
    @staticmethod
    def _get_score_types() -> list[BinaryClassificationScoreType]:
        return [BinaryClassificationScores.ACCURACY, BinaryClassificationScores.RECALL]

    @staticmethod
    def _get_array_types() -> list[BinaryClassificationArrayType]:
        return [BinaryClassificationArrays.CONFUSION_MATRIX]
