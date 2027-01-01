from matplotlib.figure import Figure

from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.artifacts.regression.scatter.plotter import RegressionScatterPlotter
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core.regression._artifacts.base import RegressionPlot
from artifact_core.regression._registries.plots import RegressionPlotRegistry
from artifact_core.regression._types.plots import RegressionPlots


@RegressionPlotRegistry.register_artifact(artifact_type=RegressionPlots.PREDICTED_VS_TRUE)
class PredictedVsTruePlot(RegressionPlot[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> Figure:
        return RegressionScatterPlotter.plot_predicted_vs_true(
            true=true_store.id_to_value,
            predicted=predicted_store.id_to_value,
            target_name=self._resource_spec.target_name,
        )


@RegressionPlotRegistry.register_artifact(artifact_type=RegressionPlots.RESIDUALS_VS_PREDICTED)
class ResidualsVsPredictedPlot(RegressionPlot[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> Figure:
        return RegressionScatterPlotter.plot_residuals_vs_predicted(
            true=true_store.id_to_value,
            predicted=predicted_store.id_to_value,
            target_name=self._resource_spec.target_name,
        )


@RegressionPlotRegistry.register_artifact(artifact_type=RegressionPlots.RESIDUAL_QQ)
class ResidualQQPlot(RegressionPlot[NoArtifactHyperparams]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> Figure:
        return RegressionScatterPlotter.plot_residual_qq(
            true=true_store.id_to_value, predicted=predicted_store.id_to_value
        )
