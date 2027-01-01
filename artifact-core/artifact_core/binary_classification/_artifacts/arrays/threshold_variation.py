from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.binary_classification.threshold_variation.curves import (
    ThresholdVariationCurveCalculator,
    ThresholdVariationCurveType,
)
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationArray
from artifact_core.binary_classification._registries.arrays import BinaryClassificationArrayRegistry
from artifact_core.binary_classification._types.arrays import BinaryClassificationArrays


@BinaryClassificationArrayRegistry.register_artifact(
    artifact_type=BinaryClassificationArrays.ROC_CURVE
)
class ROCCurveArray(BinaryClassificationArray[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: BinaryClassStore,
        classification_results: BinaryClassificationResults,
    ) -> Array:
        return ThresholdVariationCurveCalculator.compute(
            curve_type=ThresholdVariationCurveType.ROC,
            true=true_class_store.id_to_is_positive,
            probs=classification_results.id_to_prob_pos,
        )


@BinaryClassificationArrayRegistry.register_artifact(
    artifact_type=BinaryClassificationArrays.PR_CURVE
)
class PRCurveArray(BinaryClassificationArray[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: BinaryClassStore,
        classification_results: BinaryClassificationResults,
    ) -> Array:
        return ThresholdVariationCurveCalculator.compute(
            curve_type=ThresholdVariationCurveType.PR,
            true=true_class_store.id_to_is_positive,
            probs=classification_results.id_to_prob_pos,
        )


@BinaryClassificationArrayRegistry.register_artifact(
    artifact_type=BinaryClassificationArrays.DET_CURVE
)
class DETCurveArray(BinaryClassificationArray[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: BinaryClassStore,
        classification_results: BinaryClassificationResults,
    ) -> Array:
        return ThresholdVariationCurveCalculator.compute(
            curve_type=ThresholdVariationCurveType.DET,
            true=true_class_store.id_to_is_positive,
            probs=classification_results.id_to_prob_pos,
        )


@BinaryClassificationArrayRegistry.register_artifact(
    artifact_type=BinaryClassificationArrays.RECALL_THRESHOLD_CURVE
)
class RecallThresholdCurveArray(BinaryClassificationArray[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: BinaryClassStore,
        classification_results: BinaryClassificationResults,
    ) -> Array:
        return ThresholdVariationCurveCalculator.compute(
            curve_type=ThresholdVariationCurveType.RECALL_THRESHOLD,
            true=true_class_store.id_to_is_positive,
            probs=classification_results.id_to_prob_pos,
        )


@BinaryClassificationArrayRegistry.register_artifact(
    artifact_type=BinaryClassificationArrays.PRECISION_THRESHOLD_CURVE
)
class PrecisionThresholdCurveArray(BinaryClassificationArray[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: BinaryClassStore,
        classification_results: BinaryClassificationResults,
    ) -> Array:
        return ThresholdVariationCurveCalculator.compute(
            curve_type=ThresholdVariationCurveType.PRECISION_THRESHOLD,
            true=true_class_store.id_to_is_positive,
            probs=classification_results.id_to_prob_pos,
        )
