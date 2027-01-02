from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.binary_classification.score_distribution.pdf_calculator import (
    ScorePDFCalculator,
)
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationArrayCollection
from artifact_core.binary_classification._hyperparams.plot_collections.score_distribution import (
    ScoreDistributionPlotsHyperparams,
)
from artifact_core.binary_classification._registries.array_collections import (
    BinaryClassificationArrayCollectionRegistry,
)
from artifact_core.binary_classification._types.array_collections import (
    BinaryClassificationArrayCollections,
)


@BinaryClassificationArrayCollectionRegistry.register_artifact(
    artifact_type=BinaryClassificationArrayCollections.SCORE_PDFS
)
class ScorePDFArrays(BinaryClassificationArrayCollection[ScoreDistributionPlotsHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: BinaryClassStore,
        classification_results: BinaryClassificationResults,
    ) -> dict[str, Array]:
        array_collection = ScorePDFCalculator.compute_multiple(
            id_to_is_pos=true_class_store.id_to_is_positive,
            id_to_prob_pos=classification_results.id_to_prob_pos,
            splits=self._hyperparams.split_types,
        )
        result = {split_type.value: array for split_type, array in array_collection.items()}
        return result
