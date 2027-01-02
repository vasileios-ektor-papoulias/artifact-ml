from tests._support.regression.artifacts.base import DummyRegressionArtifact
from tests._support.regression.hyperparams.scores import DummyRegressionScoreHyperparams
from tests._support.regression.registries.scores import DummyRegressionScoreRegistry
from tests._support.regression.resources import DummyRegressionArtifactResources
from tests._support.regression.types.scores import (
    DummyRegressionScores,
)


@DummyRegressionScoreRegistry.register_artifact(artifact_type=DummyRegressionScores.DUMMY_SCORE)
class DummyRegressionScore(DummyRegressionArtifact[DummyRegressionScoreHyperparams, float]):
    def _compute(self, resources: DummyRegressionArtifactResources) -> float:
        total_error = sum(
            abs(
                resources.true_store.get(identifier=i) - resources.predicted_store.get(identifier=i)
            )
            for i in resources.true_store.ids
        )
        return total_error * self._hyperparams.weight
