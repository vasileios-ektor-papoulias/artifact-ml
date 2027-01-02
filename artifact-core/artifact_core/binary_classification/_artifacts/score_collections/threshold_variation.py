from artifact_core._libs.artifacts.shared.threshold_variation.calculator import (
    ThresholdVariationMetricCalculator,
)
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationScoreCollection
from artifact_core.binary_classification._hyperparams.score_collections.threshold_variation import (
    ThresholdVariationScoresHyperparams,
)
from artifact_core.binary_classification._registries.score_collections import (
    BinaryClassificationScoreCollectionRegistry,
)
from artifact_core.binary_classification._types.score_collections import (
    BinaryClassificationScoreCollections,
)


@BinaryClassificationScoreCollectionRegistry.register_artifact(
    artifact_type=BinaryClassificationScoreCollections.THRESHOLD_VARIATION_SCORES
)
class ThresholdVariationScores(
    BinaryClassificationScoreCollection[ThresholdVariationScoresHyperparams]
):
    def _evaluate_classification(
        self,
        true_class_store: BinaryClassStore,
        classification_results: BinaryClassificationResults,
    ) -> dict[str, float]:
        dict_score_collection = ThresholdVariationMetricCalculator.compute_multiple(
            metric_types=self._hyperparams.metric_types,
            true=true_class_store.id_to_is_positive,
            probs=classification_results.id_to_prob_pos,
        )
        result = {
            metric_type.value: metric_value
            for metric_type, metric_value in dict_score_collection.items()
        }
        return result
