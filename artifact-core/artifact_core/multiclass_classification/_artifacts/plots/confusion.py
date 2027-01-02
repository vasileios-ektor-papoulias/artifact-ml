from matplotlib.figure import Figure

from artifact_core._libs.artifacts.multiclass_classification.confusion.plotter import (
    MulticlassConfusionMatrixPlotter,
)
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core.multiclass_classification._artifacts.base import MulticlassClassificationPlot
from artifact_core.multiclass_classification._hyperparams.arrays.confusion import (
    ConfusionMatrixHyperparams,
)
from artifact_core.multiclass_classification._registries.plots import (
    MulticlassClassificationPlotRegistry,
)
from artifact_core.multiclass_classification._types.plots import MulticlassClassificationPlots


@MulticlassClassificationPlotRegistry.register_artifact(
    artifact_type=MulticlassClassificationPlots.CONFUSION_MATRIX_PLOT
)
class ConfusionMatrixPlot(MulticlassClassificationPlot[ConfusionMatrixHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> Figure:
        return MulticlassConfusionMatrixPlotter.plot(
            true=true_class_store.id_to_class_idx,
            predicted=classification_results.id_to_predicted_class_idx,
            class_names=true_class_store.class_names,
            normalization=self._hyperparams.normalization,
        )
