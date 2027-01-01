from dataclasses import dataclass

from artifact_core.spi.artifact import ArtifactHyperparams


@dataclass(frozen=True)
class OffsetScoreHyperparams(ArtifactHyperparams):
    offset: float


@dataclass(frozen=True)
class PowerScoreHyperparams(ArtifactHyperparams):
    exponent: int


@dataclass(frozen=True)
class CustomScoreHyperparams(ArtifactHyperparams):
    factor: float
