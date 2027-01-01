from tests._support.dummy.artifacts.base import DummyArtifact
from tests._support.dummy.hyperparams.scores import (
    CustomScoreHyperparams,
    OffsetScoreHyperparams,
    PowerScoreHyperparams,
)
from tests._support.dummy.registries.scores import DummyScoreRegistry
from tests._support.dummy.resources import DummyArtifactResources
from tests._support.dummy.types.scores import CustomScores, DummyScores


@DummyScoreRegistry.register_artifact(artifact_type=DummyScores.OFFSET_SCORE)
class OffsetScoreArtifact(DummyArtifact[OffsetScoreHyperparams, float]):
    def _compute(self, resources: DummyArtifactResources) -> float:
        return resources.x + self._hyperparams.offset


@DummyScoreRegistry.register_artifact(artifact_type=DummyScores.POWER_SCORE)
class PowerScoreArtifact(DummyArtifact[PowerScoreHyperparams, float]):
    def _compute(self, resources: DummyArtifactResources) -> float:
        return resources.x**self._hyperparams.exponent


@DummyScoreRegistry.register_artifact(artifact_type=CustomScores.CUSTOM_SCORE)
class CustomScoreArtifact(DummyArtifact[CustomScoreHyperparams, float]):
    def _compute(self, resources: DummyArtifactResources) -> float:
        return resources.x * self._hyperparams.factor
