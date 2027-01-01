from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.classification.ground_truth_prob.pdf_calculator import (
    GroundTruthProbPDFCalculator,
)
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationArray
from artifact_core.binary_classification._registries.arrays import BinaryClassificationArrayRegistry
from artifact_core.binary_classification._types.arrays import BinaryClassificationArrays


@BinaryClassificationArrayRegistry.register_artifact(
    artifact_type=BinaryClassificationArrays.GROUND_TRUTH_PROB_PDF
)
class GroundTruthProbPDFArray(BinaryClassificationArray[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: BinaryClassStore,
        classification_results: BinaryClassificationResults,
    ) -> Array:
        return GroundTruthProbPDFCalculator.compute(
            true_class_store=true_class_store, classification_results=classification_results
        )
