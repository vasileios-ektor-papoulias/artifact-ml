from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.binary_classification.threshold_variation.curves import (
    ThresholdVariationCurveCalculator,
)
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationArrayCollection
from artifact_core.binary_classification._hyperparams.plot_collections.threshold_variation import (
    ThresholdVariationCurvesHyperparams,
)
from artifact_core.binary_classification._registries.array_collections import (
    BinaryClassificationArrayCollectionRegistry,
)
from artifact_core.binary_classification._types.array_collections import (
    BinaryClassificationArrayCollections,
)


@BinaryClassificationArrayCollectionRegistry.register_artifact(
    artifact_type=BinaryClassificationArrayCollections.THRESHOLD_VARIATION_CURVES
)
class ThresholdVariationCurveArrays(
    BinaryClassificationArrayCollection[ThresholdVariationCurvesHyperparams]
):
    def _evaluate_classification(
        self,
        true_class_store: BinaryClassStore,
        classification_results: BinaryClassificationResults,
    ) -> dict[str, Array]:
        array_collection = ThresholdVariationCurveCalculator.compute_multiple(
            curve_types=self._hyperparams.curve_types,
            true=true_class_store.id_to_is_positive,
            probs=classification_results.id_to_prob_pos,
        )
        result = {curve_type.value: array for curve_type, array in array_collection.items()}
        return result
