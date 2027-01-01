from artifact_experiment.regression import (
    RegressionArrayCollectionType,
    RegressionArrayType,
    RegressionPlan,
    RegressionPlotCollectionType,
    RegressionPlotType,
    RegressionScoreCollections,
    RegressionScoreCollectionType,
    RegressionScores,
    RegressionScoreType,
)


class EmptyRegressionPlan(RegressionPlan):
    @staticmethod
    def _get_score_types() -> list[RegressionScoreType]:
        return []

    @staticmethod
    def _get_array_types() -> list[RegressionArrayType]:
        return []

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


class FilledRegressionPlan(EmptyRegressionPlan):
    @staticmethod
    def _get_score_types() -> list[RegressionScoreType]:
        return [RegressionScores.MAE]

    @staticmethod
    def _get_score_collection_types() -> list[RegressionScoreCollectionType]:
        return [RegressionScoreCollections.MAE_BY_TRUE_VALUE_BIN]
