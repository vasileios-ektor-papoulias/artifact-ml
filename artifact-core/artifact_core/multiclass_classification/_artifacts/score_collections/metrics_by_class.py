from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.artifacts.multiclass_classification.prediction_metrics.calculator import (
    ClassPredictionMetric,
    MulticlassPredictionMetricCalculator,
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
    artifact_type=MulticlassClassificationScoreCollections.PRECISION_BY_CLASS
)
class PrecisionByClass(MulticlassClassificationScoreCollection[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> dict[str, float]:
        return MulticlassPredictionMetricCalculator.compute_by_class(
            metric_type=ClassPredictionMetric.PRECISION,
            true=true_class_store.id_to_class_idx,
            predicted=classification_results.id_to_predicted_class_idx,
            class_names=true_class_store.class_names,
        )


@MulticlassClassificationScoreCollectionRegistry.register_artifact(
    artifact_type=MulticlassClassificationScoreCollections.RECALL_BY_CLASS
)
class RecallByClass(MulticlassClassificationScoreCollection[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> dict[str, float]:
        return MulticlassPredictionMetricCalculator.compute_by_class(
            metric_type=ClassPredictionMetric.RECALL,
            true=true_class_store.id_to_class_idx,
            predicted=classification_results.id_to_predicted_class_idx,
            class_names=true_class_store.class_names,
        )


@MulticlassClassificationScoreCollectionRegistry.register_artifact(
    artifact_type=MulticlassClassificationScoreCollections.F1_BY_CLASS
)
class F1ByClass(MulticlassClassificationScoreCollection[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> dict[str, float]:
        return MulticlassPredictionMetricCalculator.compute_by_class(
            metric_type=ClassPredictionMetric.F1,
            true=true_class_store.id_to_class_idx,
            predicted=classification_results.id_to_predicted_class_idx,
            class_names=true_class_store.class_names,
        )


@MulticlassClassificationScoreCollectionRegistry.register_artifact(
    artifact_type=MulticlassClassificationScoreCollections.N_ITEMS_BY_CLASS
)
class NItemsByClass(MulticlassClassificationScoreCollection[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> dict[str, float]:
        return MulticlassPredictionMetricCalculator.compute_n_items_by_class(
            true=true_class_store.id_to_class_idx, class_names=true_class_store.class_names
        )
