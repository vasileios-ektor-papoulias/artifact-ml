from artifact_core._base.core.hyperparams import NoArtifactHyperparams

from tests._support.base.artifacts.base import DummyArtifact
from tests._support.base.registries.scores import AlternativeDummyScoreRegistry
from tests._support.base.resources import DummyArtifactResources
from tests._support.base.types.scores import DummyScoreType


@AlternativeDummyScoreRegistry.register_artifact(
    artifact_type=DummyScoreType.IN_ALTERNATIVE_REGISTRY
)
class AlternativeRegistryArtifact(DummyArtifact[NoArtifactHyperparams, float]):
    def _compute(self, resources: DummyArtifactResources) -> float:
        result = resources.x * self._resource_spec.scale
        return result
