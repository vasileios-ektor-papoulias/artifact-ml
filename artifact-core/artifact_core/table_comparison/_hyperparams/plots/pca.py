from dataclasses import dataclass

from artifact_core._base.core.hyperparams import ArtifactHyperparams


@dataclass(frozen=True)
class PCAJuxtapositionPlotHyperparams(ArtifactHyperparams):
    use_categorical: bool
