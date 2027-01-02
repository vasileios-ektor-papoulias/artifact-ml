from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.multiclass_classification.confusion.calculator import (
    MulticlassConfusionCalculator,
)
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core.multiclass_classification._artifacts.base import MulticlassClassificationArray
from artifact_core.multiclass_classification._hyperparams.arrays.confusion import (
    ConfusionMatrixHyperparams,
)
from artifact_core.multiclass_classification._registries.arrays import (
    MulticlassClassificationArrayRegistry,
)
from artifact_core.multiclass_classification._types.arrays import MulticlassClassificationArrays


@MulticlassClassificationArrayRegistry.register_artifact(
    artifact_type=MulticlassClassificationArrays.CONFUSION_MATRIX
)
class ConfusionMatrix(MulticlassClassificationArray[ConfusionMatrixHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> Array:
        return MulticlassConfusionCalculator.compute(
            true=true_class_store.id_to_class_idx,
            predicted=classification_results.id_to_predicted_class_idx,
            n_classes=true_class_store.n_classes,
            normalization=self._hyperparams.normalization,
        )
