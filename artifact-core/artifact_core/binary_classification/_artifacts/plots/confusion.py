from matplotlib.figure import Figure

from artifact_core._libs.artifacts.binary_classification.confusion.plotter import (
    BinaryConfusionMatrixPlotter,
)
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationPlot
from artifact_core.binary_classification._hyperparams.plots.confusion import (
    ConfusionMatrixPlotHyperparams,
)
from artifact_core.binary_classification._registries.plots import BinaryClassificationPlotRegistry
from artifact_core.binary_classification._types.plots import BinaryClassificationPlots


@BinaryClassificationPlotRegistry.register_artifact(
    artifact_type=BinaryClassificationPlots.CONFUSION_MATRIX_PLOT
)
class ConfusionMatrixPlot(BinaryClassificationPlot[ConfusionMatrixPlotHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: BinaryClassStore,
        classification_results: BinaryClassificationResults,
    ) -> Figure:
        plot_cm = BinaryConfusionMatrixPlotter.plot(
            true=true_class_store.id_to_is_positive,
            predicted=classification_results.id_to_predicted_positive,
            normalization=self._hyperparams.normalization,
        )
        return plot_cm
