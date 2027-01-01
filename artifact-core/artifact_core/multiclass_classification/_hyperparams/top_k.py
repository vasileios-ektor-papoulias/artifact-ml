from dataclasses import dataclass

from artifact_core._base.core.hyperparams import ArtifactHyperparams


@dataclass(frozen=True)
class TopKAccuracyHyperparams(ArtifactHyperparams):
    k: int
