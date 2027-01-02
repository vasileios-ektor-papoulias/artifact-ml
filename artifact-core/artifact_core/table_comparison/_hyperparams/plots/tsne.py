from dataclasses import dataclass
from typing import Literal

from artifact_core._base.core.hyperparams import ArtifactHyperparams


@dataclass(frozen=True)
class TSNEJuxtapositionPlotHyperparams(ArtifactHyperparams):
    use_categorical: bool
    perplexity: float
    learning_rate: float | Literal["auto"]
    max_iter: int
    random_state: int = 0
