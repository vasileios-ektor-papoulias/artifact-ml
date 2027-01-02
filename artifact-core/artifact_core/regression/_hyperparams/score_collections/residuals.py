from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.tools.calculators.descriptive_stats_calculator import (
    DescriptiveStatistic,
    DescriptiveStatisticLiteral,
)
from artifact_core._utils.enums.enum_resolver import EnumResolver


@dataclass(frozen=True)
class ResidualStatsHyperparams(ArtifactHyperparams):
    stat_types: Sequence[DescriptiveStatistic]

    @classmethod
    def build(
        cls, stat_types: Sequence[DescriptiveStatistic | DescriptiveStatisticLiteral]
    ) -> Self:
        return cls(
            stat_types=[
                EnumResolver.resolve(value=stat, enum_class=DescriptiveStatistic)
                for stat in stat_types
            ]
        )


@dataclass(frozen=True)
class AbsoluteErrorQuantilesHyperparams(ArtifactHyperparams):
    quantiles: Sequence[float]


@dataclass(frozen=True)
class TrueValueBinsHyperparams(ArtifactHyperparams):
    n_bins: int
