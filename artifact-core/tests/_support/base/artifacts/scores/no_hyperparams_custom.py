from artifact_core._base.core.hyperparams import NoArtifactHyperparams

from tests._support.base.artifacts.base import DummyArtifact
from tests._support.base.registries.scores import DummyScoreRegistry
from tests._support.base.resources import DummyArtifactResources


@DummyScoreRegistry.register_custom_artifact(artifact_type="NO_HYPERPARAMS_CUSTOM_SCORE_ARTIFACT")
class NoHyperparamsCustomScoreArtifact(DummyArtifact[NoArtifactHyperparams, float]):
    def _compute(self, resources: DummyArtifactResources) -> float:
        _ = resources
        return 0
