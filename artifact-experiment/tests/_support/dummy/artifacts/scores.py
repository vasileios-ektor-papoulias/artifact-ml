from dataclasses import dataclass

from artifact_core.spi.artifact import ArtifactHyperparams

from tests._support.dummy.artifacts.base import DummyArtifact
from tests._support.dummy.hyperparams.scores import OffsetScoreHyperparams, PowerScoreHyperparams
from tests._support.dummy.registries.scores import DummyScoreRegistry
from tests._support.dummy.resources import DummyArtifactResources
from tests._support.dummy.types.scores import DummyScoreType


@DummyScoreRegistry.register_artifact(artifact_type=DummyScoreType.OFFSET_SCORE)
class OffsetScoreArtifact(DummyArtifact[OffsetScoreHyperparams, float]):
    def _compute(self, resources: DummyArtifactResources) -> float:
        return resources.x + self._hyperparams.offset


@DummyScoreRegistry.register_artifact(artifact_type=DummyScoreType.POWER_SCORE)
class PowerScoreArtifact(DummyArtifact[PowerScoreHyperparams, float]):
    def _compute(self, resources: DummyArtifactResources) -> float:
        return resources.x**self._hyperparams.exponent


@DummyScoreRegistry.register_custom_artifact_hyperparams(artifact_type="CUSTOM_SCORE")
@dataclass(frozen=True)
class CustomScoreHyperparams(ArtifactHyperparams):
    factor: float


@DummyScoreRegistry.register_custom_artifact(artifact_type="CUSTOM_SCORE")
class CustomScoreArtifact(DummyArtifact[CustomScoreHyperparams, float]):
    def _compute(self, resources: DummyArtifactResources) -> float:
        return resources.x * self._hyperparams.factor
