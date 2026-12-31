from dataclasses import dataclass

from artifact_core._base.core.hyperparams import ArtifactHyperparams


@dataclass(frozen=True)
class JSDistanceScoresHyperparams(ArtifactHyperparams):
    n_bins_cts_histogram: int
    categorical_only: bool
