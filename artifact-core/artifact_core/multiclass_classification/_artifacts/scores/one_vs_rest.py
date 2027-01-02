from artifact_core._libs.artifacts.multiclass_classification.one_vs_rest.metric_calculator import (
    OneVsRestMetricCalculator,
)
from artifact_core._libs.artifacts.shared.threshold_variation.calculator import (
    ThresholdVariationMetric,
)
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core.multiclass_classification._artifacts.base import MulticlassClassificationScore
from artifact_core.multiclass_classification._hyperparams.scores.prediction_metrics import (
    ClassAverageHyperparams,
)
from artifact_core.multiclass_classification._registries.scores import (
    MulticlassClassificationScoreRegistry,
)
from artifact_core.multiclass_classification._types.scores import MulticlassClassificationScores


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.ROC_AUC
)
class ROCAUCScore(MulticlassClassificationScore[ClassAverageHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return OneVsRestMetricCalculator.compute_average(
            metric_type=ThresholdVariationMetric.ROC_AUC,
            true=true_class_store.id_to_class_idx,
            probs=classification_results.id_to_probs,
            n_classes=true_class_store.n_classes,
            average=self._hyperparams.average,
        )


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.PR_AUC
)
class PRAUCScore(MulticlassClassificationScore[ClassAverageHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return OneVsRestMetricCalculator.compute_average(
            metric_type=ThresholdVariationMetric.PR_AUC,
            true=true_class_store.id_to_class_idx,
            probs=classification_results.id_to_probs,
            n_classes=true_class_store.n_classes,
            average=self._hyperparams.average,
        )
