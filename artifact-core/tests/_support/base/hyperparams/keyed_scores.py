from dataclasses import dataclass

from artifact_core._base.core.hyperparams import ArtifactHyperparams


@dataclass(frozen=True)
class OffsetScoreHyperparams(ArtifactHyperparams):
    offset: float


@dataclass(frozen=True)
class PowerScoreHyperparams(ArtifactHyperparams):
    exponent: int
