from matplotlib.figure import Figure

from artifact_core._libs.artifacts.multiclass_classification.confusion.plotter import (
    MulticlassConfusionMatrixPlotter,
)
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core.multiclass_classification._artifacts.base import (
    MulticlassClassificationPlotCollection,
)
from artifact_core.multiclass_classification._hyperparams.array_collections.confusion import (
    ConfusionMatrixCollectionHyperparams,
)
from artifact_core.multiclass_classification._registries.plot_collections import (
    MulticlassClassificationPlotCollectionRegistry,
)
from artifact_core.multiclass_classification._types.plot_collections import (
    MulticlassClassificationPlotCollections,
)


@MulticlassClassificationPlotCollectionRegistry.register_artifact(
    artifact_type=MulticlassClassificationPlotCollections.CONFUSION_MATRIX_PLOTS
)
class ConfusionMatrixPlots(
    MulticlassClassificationPlotCollection[ConfusionMatrixCollectionHyperparams]
):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> dict[str, Figure]:
        normalization_to_plot = MulticlassConfusionMatrixPlotter.plot_multiple(
            true=true_class_store.id_to_class_idx,
            predicted=classification_results.id_to_predicted_class_idx,
            class_names=true_class_store.class_names,
            normalization_types=self._hyperparams.normalization_types,
        )
        return {normalization.value: plot for normalization, plot in normalization_to_plot.items()}
