from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.shared.ground_truth_prob.pdf_calculator import (
    GroundTruthProbPDFCalculator,
)
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core.multiclass_classification._artifacts.base import MulticlassClassificationArray
from artifact_core.multiclass_classification._registries.arrays import (
    MulticlassClassificationArrayRegistry,
)
from artifact_core.multiclass_classification._types.arrays import MulticlassClassificationArrays


@MulticlassClassificationArrayRegistry.register_artifact(
    artifact_type=MulticlassClassificationArrays.GROUND_TRUTH_PROB_PDF
)
class GroundTruthProbPDFArray(MulticlassClassificationArray[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> Array:
        return GroundTruthProbPDFCalculator.compute(
            true_class_store=true_class_store, classification_results=classification_results
        )
