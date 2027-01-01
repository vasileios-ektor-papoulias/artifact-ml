from artifact_core._base.core.hyperparams import NoArtifactHyperparams

from tests._support.base.artifacts.base import DummyArtifact
from tests._support.base.resources import DummyArtifactResources


class UnregisteredArtifact(DummyArtifact[NoArtifactHyperparams, float]):
    def _compute(self, resources: DummyArtifactResources) -> float:
        _ = resources
        return 0.0
