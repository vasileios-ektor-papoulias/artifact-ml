from artifact_experiment.multiclass_classification import (
    MulticlassClassificationArrayCollectionType,
    MulticlassClassificationArrayType,
    MulticlassClassificationPlan,
    MulticlassClassificationPlotCollectionType,
    MulticlassClassificationPlotType,
    MulticlassClassificationScoreCollections,
    MulticlassClassificationScoreCollectionType,
    MulticlassClassificationScores,
    MulticlassClassificationScoreType,
)


class EmptyMulticlassClassificationPlan(MulticlassClassificationPlan):
    @staticmethod
    def _get_score_types() -> list[MulticlassClassificationScoreType]:
        return []

    @staticmethod
    def _get_array_types() -> list[MulticlassClassificationArrayType]:
        return []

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


class FilledMulticlassClassificationPlan(EmptyMulticlassClassificationPlan):
    @staticmethod
    def _get_score_types() -> list[MulticlassClassificationScoreType]:
        return [MulticlassClassificationScores.ACCURACY]

    @staticmethod
    def _get_score_collection_types() -> list[MulticlassClassificationScoreCollectionType]:
        return [MulticlassClassificationScoreCollections.RECALL_BY_CLASS]
