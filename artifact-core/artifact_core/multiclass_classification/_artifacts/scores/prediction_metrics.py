from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.artifacts.multiclass_classification.prediction_metrics.calculator import (
    ClassPredictionMetric,
    MulticlassPredictionMetric,
    MulticlassPredictionMetricCalculator,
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
    artifact_type=MulticlassClassificationScores.ACCURACY
)
class AccuracyScore(MulticlassClassificationScore[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return MulticlassPredictionMetricCalculator.compute(
            metric_type=MulticlassPredictionMetric.ACCURACY,
            true=true_class_store.id_to_class_idx,
            predicted=classification_results.id_to_predicted_class_idx,
        )


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.BALANCED_ACCURACY
)
class BalancedAccuracyScore(MulticlassClassificationScore[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return MulticlassPredictionMetricCalculator.compute(
            metric_type=MulticlassPredictionMetric.BALANCED_ACCURACY,
            true=true_class_store.id_to_class_idx,
            predicted=classification_results.id_to_predicted_class_idx,
        )


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.PRECISION
)
class PrecisionScore(MulticlassClassificationScore[ClassAverageHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return MulticlassPredictionMetricCalculator.compute_average(
            metric_type=ClassPredictionMetric.PRECISION,
            true=true_class_store.id_to_class_idx,
            predicted=classification_results.id_to_predicted_class_idx,
            average=self._hyperparams.average,
        )


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.RECALL
)
class RecallScore(MulticlassClassificationScore[ClassAverageHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return MulticlassPredictionMetricCalculator.compute_average(
            metric_type=ClassPredictionMetric.RECALL,
            true=true_class_store.id_to_class_idx,
            predicted=classification_results.id_to_predicted_class_idx,
            average=self._hyperparams.average,
        )


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.F1
)
class F1Score(MulticlassClassificationScore[ClassAverageHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return MulticlassPredictionMetricCalculator.compute_average(
            metric_type=ClassPredictionMetric.F1,
            true=true_class_store.id_to_class_idx,
            predicted=classification_results.id_to_predicted_class_idx,
            average=self._hyperparams.average,
        )


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.MCC
)
class MCCScore(MulticlassClassificationScore[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return MulticlassPredictionMetricCalculator.compute(
            metric_type=MulticlassPredictionMetric.MCC,
            true=true_class_store.id_to_class_idx,
            predicted=classification_results.id_to_predicted_class_idx,
        )


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.COHEN_KAPPA
)
class CohenKappaScore(MulticlassClassificationScore[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return MulticlassPredictionMetricCalculator.compute(
            metric_type=MulticlassPredictionMetric.COHEN_KAPPA,
            true=true_class_store.id_to_class_idx,
            predicted=classification_results.id_to_predicted_class_idx,
        )
