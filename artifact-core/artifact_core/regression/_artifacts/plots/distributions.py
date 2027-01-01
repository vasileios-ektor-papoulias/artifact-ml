from matplotlib.figure import Figure

from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.artifacts.regression.distributions.plotter import (
    RegressionDistributionPlotter,
)
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core.regression._artifacts.base import RegressionPlot
from artifact_core.regression._registries.plots import RegressionPlotRegistry
from artifact_core.regression._types.plots import RegressionPlots


@RegressionPlotRegistry.register_artifact(artifact_type=RegressionPlots.RESIDUAL_PDF)
class ResidualPDFPlot(RegressionPlot[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> Figure:
        return RegressionDistributionPlotter.plot_residual_pdf(
            true=true_store.id_to_value, predicted=predicted_store.id_to_value
        )


@RegressionPlotRegistry.register_artifact(artifact_type=RegressionPlots.ABSOLUTE_ERROR_CDF)
class AbsoluteErrorCDFPlot(RegressionPlot[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> Figure:
        return RegressionDistributionPlotter.plot_absolute_error_cdf(
            true=true_store.id_to_value, predicted=predicted_store.id_to_value
        )


@RegressionPlotRegistry.register_artifact(artifact_type=RegressionPlots.TRUE_AND_PREDICTED_PDF)
class TrueAndPredictedPDFPlot(RegressionPlot[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> Figure:
        return RegressionDistributionPlotter.plot_target_pdf(
            true=true_store.id_to_value,
            predicted=predicted_store.id_to_value,
            target_name=self._resource_spec.target_name,
        )
