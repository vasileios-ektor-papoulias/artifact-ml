from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.regression.scatter.calculator import RegressionScatterCalculator
from artifact_core._libs.artifacts.regression.scatter.qq_calculator import ResidualQQCalculator
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core.regression._artifacts.base import RegressionArray
from artifact_core.regression._registries.arrays import RegressionArrayRegistry
from artifact_core.regression._types.arrays import RegressionArrays


@RegressionArrayRegistry.register_artifact(artifact_type=RegressionArrays.PREDICTED_VS_TRUE)
class PredictedVsTrueArray(RegressionArray[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> Array:
        return RegressionScatterCalculator.compute_predicted_vs_true(
            true=true_store.id_to_value, predicted=predicted_store.id_to_value
        )


@RegressionArrayRegistry.register_artifact(artifact_type=RegressionArrays.RESIDUALS_VS_PREDICTED)
class ResidualsVsPredictedArray(RegressionArray[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> Array:
        return RegressionScatterCalculator.compute_residuals_vs_predicted(
            true=true_store.id_to_value, predicted=predicted_store.id_to_value
        )


@RegressionArrayRegistry.register_artifact(artifact_type=RegressionArrays.RESIDUAL_QQ)
class ResidualQQArray(RegressionArray[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> Array:
        return ResidualQQCalculator.compute(
            true=true_store.id_to_value, predicted=predicted_store.id_to_value
        )
