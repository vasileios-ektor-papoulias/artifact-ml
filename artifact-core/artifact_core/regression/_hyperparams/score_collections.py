from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.tools.calculators.descriptive_stats_calculator import (
    DescriptiveStatistic,
    DescriptiveStatisticLiteral,
)


@dataclass(frozen=True)
class ResidualStatsHyperparams(ArtifactHyperparams):
    stat_types: Sequence[DescriptiveStatistic]

    @classmethod
    def build(
        cls, stat_types: Sequence[DescriptiveStatistic | DescriptiveStatisticLiteral]
    ) -> Self:
        return cls(
            stat_types=[
                stat if isinstance(stat, DescriptiveStatistic) else DescriptiveStatistic[stat]
                for stat in stat_types
            ]
        )


@dataclass(frozen=True)
class AbsoluteErrorQuantilesHyperparams(ArtifactHyperparams):
    quantiles: Sequence[float]


@dataclass(frozen=True)
class TrueValueBinsHyperparams(ArtifactHyperparams):
    n_bins: int
