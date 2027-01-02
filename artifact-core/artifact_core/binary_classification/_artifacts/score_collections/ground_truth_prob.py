from artifact_core._libs.artifacts.shared.ground_truth_prob.stats_calculator import (
    GroundTruthProbStatsCalculator,
)
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationScoreCollection
from artifact_core.binary_classification._hyperparams.score_collections.ground_truth_prob import (
    GroundTruthProbStatsHyperparams,
)
from artifact_core.binary_classification._registries.score_collections import (
    BinaryClassificationScoreCollectionRegistry,
)
from artifact_core.binary_classification._types.score_collections import (
    BinaryClassificationScoreCollections,
)


@BinaryClassificationScoreCollectionRegistry.register_artifact(
    artifact_type=BinaryClassificationScoreCollections.GROUND_TRUTH_PROB_STATS
)
class GroundTruthProbStats(BinaryClassificationScoreCollection[GroundTruthProbStatsHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: BinaryClassStore,
        classification_results: BinaryClassificationResults,
    ) -> dict[str, float]:
        dict_scores = GroundTruthProbStatsCalculator.compute_multiple(
            stats=self._hyperparams.stat_types,
            true_class_store=true_class_store,
            classification_results=classification_results,
        )
        result = {stat_type.value: stat_value for stat_type, stat_value in dict_scores.items()}
        return result
