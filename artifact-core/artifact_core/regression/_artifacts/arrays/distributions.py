from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.regression.distributions.calculator import (
    RegressionDistributionCalculator,
)
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core.regression._artifacts.base import RegressionArray
from artifact_core.regression._registries.arrays import RegressionArrayRegistry
from artifact_core.regression._types.arrays import RegressionArrays


@RegressionArrayRegistry.register_artifact(artifact_type=RegressionArrays.RESIDUAL_PDF)
class ResidualPDFArray(RegressionArray[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> Array:
        return RegressionDistributionCalculator.compute_residual_pdf(
            true=true_store.id_to_value, predicted=predicted_store.id_to_value
        )


@RegressionArrayRegistry.register_artifact(artifact_type=RegressionArrays.ABSOLUTE_ERROR_CDF)
class AbsoluteErrorCDFArray(RegressionArray[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> Array:
        return RegressionDistributionCalculator.compute_absolute_error_cdf(
            true=true_store.id_to_value, predicted=predicted_store.id_to_value
        )


@RegressionArrayRegistry.register_artifact(artifact_type=RegressionArrays.TRUE_AND_PREDICTED_PDF)
class TrueAndPredictedPDFArray(RegressionArray[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> Array:
        return RegressionDistributionCalculator.compute_target_pdf(
            true=true_store.id_to_value, predicted=predicted_store.id_to_value
        )
