from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.multiclass_classification.confusion.calculator import (
    MulticlassConfusionCalculator,
)
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core.multiclass_classification._artifacts.base import (
    MulticlassClassificationArrayCollection,
)
from artifact_core.multiclass_classification._hyperparams.array_collections.confusion import (
    ConfusionMatrixCollectionHyperparams,
)
from artifact_core.multiclass_classification._registries.array_collections import (
    MulticlassClassificationArrayCollectionRegistry,
)
from artifact_core.multiclass_classification._types.array_collections import (
    MulticlassClassificationArrayCollections,
)


@MulticlassClassificationArrayCollectionRegistry.register_artifact(
    artifact_type=MulticlassClassificationArrayCollections.CONFUSION_MATRICES
)
class ConfusionMatrixArrays(
    MulticlassClassificationArrayCollection[ConfusionMatrixCollectionHyperparams]
):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> dict[str, Array]:
        normalization_to_array = MulticlassConfusionCalculator.compute_multiple(
            true=true_class_store.id_to_class_idx,
            predicted=classification_results.id_to_predicted_class_idx,
            n_classes=true_class_store.n_classes,
            normalization_types=self._hyperparams.normalization_types,
        )
        return {
            normalization.value: array for normalization, array in normalization_to_array.items()
        }
