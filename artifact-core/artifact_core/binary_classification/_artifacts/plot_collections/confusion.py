from matplotlib.figure import Figure

from artifact_core._libs.artifacts.binary_classification.confusion.plotter import (
    BinaryConfusionMatrixPlotter,
)
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationPlotCollection
from artifact_core.binary_classification._hyperparams.plot_collections.confusion import (
    ConfusionMatrixPlotCollectionHyperparams,
)
from artifact_core.binary_classification._registries.plot_collections import (
    BinaryClassificationPlotCollectionRegistry,
)
from artifact_core.binary_classification._types.plot_collections import (
    BinaryClassificationPlotCollections,
)


@BinaryClassificationPlotCollectionRegistry.register_artifact(
    artifact_type=BinaryClassificationPlotCollections.CONFUSION_MATRIX_PLOTS
)
class ConfusionMatrixPlotCollection(
    BinaryClassificationPlotCollection[ConfusionMatrixPlotCollectionHyperparams]
):
    def _evaluate_classification(
        self,
        true_class_store: BinaryClassStore,
        classification_results: BinaryClassificationResults,
    ) -> dict[str, Figure]:
        plot_collection = BinaryConfusionMatrixPlotter.plot_multiple(
            true=true_class_store.id_to_is_positive,
            predicted=classification_results.id_to_predicted_positive,
            normalization_types=self._hyperparams.normalization_types,
        )
        result = {plot_type.value: plot for plot_type, plot in plot_collection.items()}
        return result
