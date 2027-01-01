from artifact_core._base.core.hyperparams import NoArtifactHyperparams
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
from artifact_core.multiclass_classification._artifacts.base import (
    MulticlassClassificationScoreCollection,
)
from artifact_core.multiclass_classification._registries.score_collections import (
    MulticlassClassificationScoreCollectionRegistry,
)
from artifact_core.multiclass_classification._types.score_collections import (
    MulticlassClassificationScoreCollections,
)


@MulticlassClassificationScoreCollectionRegistry.register_artifact(
    artifact_type=MulticlassClassificationScoreCollections.ROC_AUC_BY_CLASS
)
class ROCAUCByClass(MulticlassClassificationScoreCollection[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> dict[str, float]:
        return OneVsRestMetricCalculator.compute_by_class(
            metric_type=ThresholdVariationMetric.ROC_AUC,
            true=true_class_store.id_to_class_idx,
            probs=classification_results.id_to_probs,
            class_names=true_class_store.class_names,
        )


@MulticlassClassificationScoreCollectionRegistry.register_artifact(
    artifact_type=MulticlassClassificationScoreCollections.PR_AUC_BY_CLASS
)
class PRAUCByClass(MulticlassClassificationScoreCollection[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> dict[str, float]:
        return OneVsRestMetricCalculator.compute_by_class(
            metric_type=ThresholdVariationMetric.PR_AUC,
            true=true_class_store.id_to_class_idx,
            probs=classification_results.id_to_probs,
            class_names=true_class_store.class_names,
        )
