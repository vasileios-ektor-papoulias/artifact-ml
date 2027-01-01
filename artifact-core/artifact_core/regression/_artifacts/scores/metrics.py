from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.artifacts.regression.metrics.calculator import (
    RegressionMetric,
    RegressionMetricCalculator,
)
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core.regression._artifacts.base import RegressionScore
from artifact_core.regression._registries.scores import RegressionScoreRegistry
from artifact_core.regression._types.scores import RegressionScores


@RegressionScoreRegistry.register_artifact(artifact_type=RegressionScores.MAE)
class MAEScore(RegressionScore[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> float:
        return RegressionMetricCalculator.compute(
            metric_type=RegressionMetric.MAE,
            true=true_store.id_to_value,
            predicted=predicted_store.id_to_value,
        )


@RegressionScoreRegistry.register_artifact(artifact_type=RegressionScores.MSE)
class MSEScore(RegressionScore[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> float:
        return RegressionMetricCalculator.compute(
            metric_type=RegressionMetric.MSE,
            true=true_store.id_to_value,
            predicted=predicted_store.id_to_value,
        )


@RegressionScoreRegistry.register_artifact(artifact_type=RegressionScores.RMSE)
class RMSEScore(RegressionScore[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> float:
        return RegressionMetricCalculator.compute(
            metric_type=RegressionMetric.RMSE,
            true=true_store.id_to_value,
            predicted=predicted_store.id_to_value,
        )


@RegressionScoreRegistry.register_artifact(artifact_type=RegressionScores.MEDIAN_ABSOLUTE_ERROR)
class MedianAbsoluteErrorScore(RegressionScore[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> float:
        return RegressionMetricCalculator.compute(
            metric_type=RegressionMetric.MEDIAN_ABSOLUTE_ERROR,
            true=true_store.id_to_value,
            predicted=predicted_store.id_to_value,
        )


@RegressionScoreRegistry.register_artifact(artifact_type=RegressionScores.MAX_ERROR)
class MaxErrorScore(RegressionScore[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> float:
        return RegressionMetricCalculator.compute(
            metric_type=RegressionMetric.MAX_ERROR,
            true=true_store.id_to_value,
            predicted=predicted_store.id_to_value,
        )


@RegressionScoreRegistry.register_artifact(artifact_type=RegressionScores.MEAN_ERROR)
class MeanErrorScore(RegressionScore[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> float:
        return RegressionMetricCalculator.compute(
            metric_type=RegressionMetric.MEAN_ERROR,
            true=true_store.id_to_value,
            predicted=predicted_store.id_to_value,
        )


@RegressionScoreRegistry.register_artifact(artifact_type=RegressionScores.R2)
class R2Score(RegressionScore[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> float:
        return RegressionMetricCalculator.compute(
            metric_type=RegressionMetric.R2,
            true=true_store.id_to_value,
            predicted=predicted_store.id_to_value,
        )


@RegressionScoreRegistry.register_artifact(artifact_type=RegressionScores.EXPLAINED_VARIANCE)
class ExplainedVarianceScore(RegressionScore[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> float:
        return RegressionMetricCalculator.compute(
            metric_type=RegressionMetric.EXPLAINED_VARIANCE,
            true=true_store.id_to_value,
            predicted=predicted_store.id_to_value,
        )


@RegressionScoreRegistry.register_artifact(artifact_type=RegressionScores.MAPE)
class MAPEScore(RegressionScore[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> float:
        return RegressionMetricCalculator.compute(
            metric_type=RegressionMetric.MAPE,
            true=true_store.id_to_value,
            predicted=predicted_store.id_to_value,
        )


@RegressionScoreRegistry.register_artifact(artifact_type=RegressionScores.PEARSON_CORRELATION)
class PearsonCorrelationScore(RegressionScore[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> float:
        return RegressionMetricCalculator.compute(
            metric_type=RegressionMetric.PEARSON_CORRELATION,
            true=true_store.id_to_value,
            predicted=predicted_store.id_to_value,
        )


@RegressionScoreRegistry.register_artifact(artifact_type=RegressionScores.SPEARMAN_CORRELATION)
class SpearmanCorrelationScore(RegressionScore[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> float:
        return RegressionMetricCalculator.compute(
            metric_type=RegressionMetric.SPEARMAN_CORRELATION,
            true=true_store.id_to_value,
            predicted=predicted_store.id_to_value,
        )
