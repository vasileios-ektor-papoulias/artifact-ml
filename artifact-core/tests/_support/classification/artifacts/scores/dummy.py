from tests._support.classification.artifacts.base import DummyClassificationArtifact
from tests._support.classification.hyperparams.scores import DummyClassificationScoreHyperparams
from tests._support.classification.registries.scores import DummyClassificationScoreRegistry
from tests._support.classification.resources import DummyClassificationArtifactResources
from tests._support.classification.types.scores import (
    DummyClassificationScores,
)


@DummyClassificationScoreRegistry.register_artifact(
    artifact_type=DummyClassificationScores.DUMMY_SCORE
)
class DummyClassificationScore(
    DummyClassificationArtifact[DummyClassificationScoreHyperparams, float]
):
    def _compute(self, resources: DummyClassificationArtifactResources) -> float:
        true_class_store = resources.true_class_store
        classification_results = resources.classification_results
        correct = 0
        total = 0
        for identifier in true_class_store.ids:
            true_idx = true_class_store.get_class_idx(identifier=identifier)
            pred_idx = classification_results.get_predicted_index(identifier=identifier)
            if true_idx == pred_idx:
                correct += 1
            total += 1
        if total == 0:
            return 0.0
        accuracy = correct / total
        result = accuracy * self._hyperparams.weight
        return result
