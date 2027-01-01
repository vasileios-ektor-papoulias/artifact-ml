from artifact_torch.regression import (
    RegressionArrayCollectionType,
    RegressionArrayType,
    RegressionPlan,
    RegressionPlotCollectionType,
    RegressionPlots,
    RegressionPlotType,
    RegressionScoreCollections,
    RegressionScoreCollectionType,
    RegressionScores,
    RegressionScoreType,
)


class HeartRatePlan(RegressionPlan):
    @staticmethod
    def _get_score_types() -> list[RegressionScoreType]:
        return [
            RegressionScores.MAE,
            RegressionScores.RMSE,
            RegressionScores.MEAN_ERROR,
            RegressionScores.R2,
        ]

    @staticmethod
    def _get_array_types() -> list[RegressionArrayType]:
        return []

    @staticmethod
    def _get_plot_types() -> list[RegressionPlotType]:
        return [
            RegressionPlots.PREDICTED_VS_TRUE,
            RegressionPlots.RESIDUALS_VS_PREDICTED,
            RegressionPlots.TRUE_AND_PREDICTED_PDF,
        ]

    @staticmethod
    def _get_score_collection_types() -> list[RegressionScoreCollectionType]:
        return [RegressionScoreCollections.MAE_BY_TRUE_VALUE_BIN]

    @staticmethod
    def _get_array_collection_types() -> list[RegressionArrayCollectionType]:
        return []

    @staticmethod
    def _get_plot_collection_types() -> list[RegressionPlotCollectionType]:
        return []
