from artifact_core._libs.artifacts.shared.ground_truth_prob.stats_calculator import (
    GroundTruthProbStatsCalculator,
)
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core.multiclass_classification._artifacts.base import (
    MulticlassClassificationScoreCollection,
)
from artifact_core.multiclass_classification._hyperparams.score_collections.ground_truth_prob import (  # noqa: E501
    GroundTruthProbStatsHyperparams,
)
from artifact_core.multiclass_classification._registries.score_collections import (
    MulticlassClassificationScoreCollectionRegistry,
)
from artifact_core.multiclass_classification._types.score_collections import (
    MulticlassClassificationScoreCollections,
)


@MulticlassClassificationScoreCollectionRegistry.register_artifact(
    artifact_type=MulticlassClassificationScoreCollections.GROUND_TRUTH_PROB_STATS
)
class GroundTruthProbStats(
    MulticlassClassificationScoreCollection[GroundTruthProbStatsHyperparams]
):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> dict[str, float]:
        stat_to_score = GroundTruthProbStatsCalculator.compute_multiple(
            stats=self._hyperparams.stat_types,
            true_class_store=true_class_store,
            classification_results=classification_results,
        )
        return {stat.value: score for stat, score in stat_to_score.items()}
