from matplotlib.figure import Figure

from artifact_core._libs.artifacts.binary_classification.threshold_variation.plotter import (
    ThresholdVariationCurvePlotter,
)
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationPlotCollection
from artifact_core.binary_classification._hyperparams.plot_collections.threshold_variation import (
    ThresholdVariationCurvesHyperparams,
)
from artifact_core.binary_classification._registries.plot_collections import (
    BinaryClassificationPlotCollectionRegistry,
)
from artifact_core.binary_classification._types.plot_collections import (
    BinaryClassificationPlotCollections,
)


@BinaryClassificationPlotCollectionRegistry.register_artifact(
    artifact_type=BinaryClassificationPlotCollections.THRESHOLD_VARIATION_CURVES
)
class ThresholdVariationCurves(
    BinaryClassificationPlotCollection[ThresholdVariationCurvesHyperparams]
):
    def _evaluate_classification(
        self,
        true_class_store: BinaryClassStore,
        classification_results: BinaryClassificationResults,
    ) -> dict[str, Figure]:
        plot_collection = ThresholdVariationCurvePlotter.plot_multiple(
            curve_types=self._hyperparams.curve_types,
            true=true_class_store.id_to_is_positive,
            probs=classification_results.id_to_prob_pos,
        )
        result = {curve_type.value: plot for curve_type, plot in plot_collection.items()}
        return result
