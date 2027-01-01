from artifact_core._base.primitives.artifact_type import ArtifactCatalog

from tests._support.base.artifacts.base import DummyArtifact
from tests._support.base.hyperparams.scores import CustomScoreHyperparams
from tests._support.base.registries.scores import DummyScoreRegistry
from tests._support.base.resources import DummyArtifactResources
from tests._support.base.types.scores import DummyScoreType


class CustomScores(ArtifactCatalog):
    CUSTOM_SCORE_ARTIFACT = DummyScoreType(hyperparams_class=CustomScoreHyperparams)


@DummyScoreRegistry.register_artifact(artifact_type=CustomScores.CUSTOM_SCORE_ARTIFACT)
class CustomScoreArtifact(DummyArtifact[CustomScoreHyperparams, float]):
    def _compute(self, resources: DummyArtifactResources) -> float:
        _ = resources
        return self._hyperparams.result
