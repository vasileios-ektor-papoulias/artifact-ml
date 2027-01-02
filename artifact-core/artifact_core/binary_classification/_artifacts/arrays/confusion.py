from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.binary_classification.confusion.calculator import (
    NormalizedConfusionCalculator,
)
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationArray
from artifact_core.binary_classification._hyperparams.arrays.confusion import (
    ConfusionMatrixHyperparams,
)
from artifact_core.binary_classification._registries.arrays import BinaryClassificationArrayRegistry
from artifact_core.binary_classification._types.arrays import BinaryClassificationArrays


@BinaryClassificationArrayRegistry.register_artifact(
    artifact_type=BinaryClassificationArrays.CONFUSION_MATRIX
)
class ConfusionMatrix(BinaryClassificationArray[ConfusionMatrixHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: BinaryClassStore,
        classification_results: BinaryClassificationResults,
    ) -> Array:
        arr_cm = NormalizedConfusionCalculator.compute_normalized_confusion_matrix(
            true=true_class_store.id_to_is_positive,
            predicted=classification_results.id_to_predicted_positive,
            normalization=self._hyperparams.normalization,
        )
        return arr_cm
