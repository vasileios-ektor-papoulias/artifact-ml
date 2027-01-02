from dataclasses import dataclass

from artifact_core._base.core.hyperparams import ArtifactHyperparams


@dataclass(frozen=True)
class MeanJSDistanceScoreHyperparams(ArtifactHyperparams):
    n_bins_cts_histogram: int
    categorical_only: bool
