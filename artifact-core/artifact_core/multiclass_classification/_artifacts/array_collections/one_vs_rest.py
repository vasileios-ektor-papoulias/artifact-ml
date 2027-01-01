from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.multiclass_classification.one_vs_rest.curves import (
    OneVsRestCurveCalculator,
)
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core.multiclass_classification._artifacts.base import (
    MulticlassClassificationArrayCollection,
)
from artifact_core.multiclass_classification._registries.array_collections import (
    MulticlassClassificationArrayCollectionRegistry,
)
from artifact_core.multiclass_classification._types.array_collections import (
    MulticlassClassificationArrayCollections,
)


@MulticlassClassificationArrayCollectionRegistry.register_artifact(
    artifact_type=MulticlassClassificationArrayCollections.ROC_CURVES
)
class ROCCurveArrays(MulticlassClassificationArrayCollection[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> dict[str, Array]:
        return OneVsRestCurveCalculator.compute_roc_curves(
            true=true_class_store.id_to_class_idx,
            probs=classification_results.id_to_probs,
            class_names=true_class_store.class_names,
        )


@MulticlassClassificationArrayCollectionRegistry.register_artifact(
    artifact_type=MulticlassClassificationArrayCollections.PR_CURVES
)
class PRCurveArrays(MulticlassClassificationArrayCollection[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> dict[str, Array]:
        return OneVsRestCurveCalculator.compute_pr_curves(
            true=true_class_store.id_to_class_idx,
            probs=classification_results.id_to_probs,
            class_names=true_class_store.class_names,
        )
