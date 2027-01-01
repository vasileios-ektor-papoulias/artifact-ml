from dataclasses import dataclass

from artifact_core._base.core.hyperparams import ArtifactHyperparams


@dataclass(frozen=True)
class DummyScoreHyperparams(ArtifactHyperparams):
    adjust_scale: bool


@dataclass(frozen=True)
class CustomScoreHyperparams(ArtifactHyperparams):
    result: float
