from dataclasses import dataclass

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams

from tests._support.base.artifacts.base import DummyArtifact
from tests._support.base.hyperparams.keyed_scores import (
    OffsetScoreHyperparams,
    PowerScoreHyperparams,
)
from tests._support.base.registries.keyed_scores import DummyKeyedScoreRegistry
from tests._support.base.resources import DummyArtifactResources
from tests._support.base.types.keyed_scores import DummyKeyedScoreType


@DummyKeyedScoreRegistry.register_artifact(artifact_type=DummyKeyedScoreType.OFFSET_SCORE)
class OffsetScoreArtifact(DummyArtifact[OffsetScoreHyperparams, float]):
    def _compute(self, resources: DummyArtifactResources) -> float:
        assert self._hyperparams is not None
        return resources.x + self._hyperparams.offset


@DummyKeyedScoreRegistry.register_artifact(artifact_type=DummyKeyedScoreType.POWER_SCORE)
class PowerScoreArtifact(DummyArtifact[PowerScoreHyperparams, float]):
    def _compute(self, resources: DummyArtifactResources) -> float:
        assert self._hyperparams is not None
        return resources.x**self._hyperparams.exponent


@DummyKeyedScoreRegistry.register_artifact(artifact_type=DummyKeyedScoreType.IDENTITY_SCORE)
class IdentityScoreArtifact(DummyArtifact[NoArtifactHyperparams, float]):
    def _compute(self, resources: DummyArtifactResources) -> float:
        return resources.x


@DummyKeyedScoreRegistry.register_artifact(artifact_type=DummyKeyedScoreType.NEGATED_SCORE)
class NegatedScoreArtifact(DummyArtifact[NoArtifactHyperparams, float]):
    def _compute(self, resources: DummyArtifactResources) -> float:
        return -resources.x


@DummyKeyedScoreRegistry.register_artifact_hyperparams(
    artifact_type=DummyKeyedScoreType.STRING_VALUED_SCORE
)
@dataclass(frozen=True)
class StringValuedScoreHyperparams(ArtifactHyperparams):
    factor: float


@DummyKeyedScoreRegistry.register_artifact(artifact_type=DummyKeyedScoreType.STRING_VALUED_SCORE)
class StringValuedScoreArtifact(DummyArtifact[StringValuedScoreHyperparams, float]):
    def _compute(self, resources: DummyArtifactResources) -> float:
        assert self._hyperparams is not None
        return resources.x * self._hyperparams.factor


@DummyKeyedScoreRegistry.register_custom_artifact_hyperparams(artifact_type="CUSTOM_SCORE")
@dataclass(frozen=True)
class CustomKeyedRegistryScoreHyperparams(ArtifactHyperparams):
    result: float


@DummyKeyedScoreRegistry.register_custom_artifact(artifact_type="CUSTOM_SCORE")
class CustomKeyedRegistryScoreArtifact(DummyArtifact[CustomKeyedRegistryScoreHyperparams, float]):
    def _compute(self, resources: DummyArtifactResources) -> float:
        _ = resources
        assert self._hyperparams is not None
        return self._hyperparams.result
