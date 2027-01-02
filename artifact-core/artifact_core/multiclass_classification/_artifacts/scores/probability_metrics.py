from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.artifacts.multiclass_classification.probability_metrics.calculator import (
    MulticlassProbabilityMetricCalculator,
)
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core.multiclass_classification._artifacts.base import MulticlassClassificationScore
from artifact_core.multiclass_classification._hyperparams.scores.probability_metrics import (
    TopKAccuracyHyperparams,
)
from artifact_core.multiclass_classification._registries.scores import (
    MulticlassClassificationScoreRegistry,
)
from artifact_core.multiclass_classification._types.scores import MulticlassClassificationScores


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.TOP_K_ACCURACY
)
class TopKAccuracyScore(MulticlassClassificationScore[TopKAccuracyHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return MulticlassProbabilityMetricCalculator.compute_top_k_accuracy(
            true=true_class_store.id_to_class_idx,
            probs=classification_results.id_to_probs,
            k=self._hyperparams.k,
        )


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.LOG_LOSS
)
class LogLossScore(MulticlassClassificationScore[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return MulticlassProbabilityMetricCalculator.compute_log_loss(
            true=true_class_store.id_to_class_idx, probs=classification_results.id_to_probs
        )
