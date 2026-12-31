from dataclasses import dataclass
from typing import Type, TypeVar, Union

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.artifacts.table_comparison.correlations.calculator import (
    CategoricalAssociationType,
    CategoricalAssociationTypeLiteral,
    ContinuousAssociationType,
    ContinuousAssociationTypeLiteral,
)

CorrelationHeatmapJuxtapositionPlotHyperparamsT = TypeVar(
    "CorrelationHeatmapJuxtapositionPlotHyperparamsT",
    bound="CorrelationHeatmapJuxtapositionPlotHyperparams",
)


@dataclass(frozen=True)
class CorrelationHeatmapJuxtapositionPlotHyperparams(ArtifactHyperparams):
    categorical_association_type: CategoricalAssociationType
    continuous_association_type: ContinuousAssociationType

    @classmethod
    def build(
        cls: Type[CorrelationHeatmapJuxtapositionPlotHyperparamsT],
        categorical_association_type: Union[
            CategoricalAssociationType, CategoricalAssociationTypeLiteral
        ],
        continuous_association_type: Union[
            ContinuousAssociationType, ContinuousAssociationTypeLiteral
        ],
    ) -> CorrelationHeatmapJuxtapositionPlotHyperparamsT:
        if isinstance(categorical_association_type, str):
            categorical_association_type = CategoricalAssociationType[categorical_association_type]
        if isinstance(continuous_association_type, str):
            continuous_association_type = ContinuousAssociationType[continuous_association_type]
        correlation_comparison_heatmap_hyperparams = cls(
            categorical_association_type=categorical_association_type,
            continuous_association_type=continuous_association_type,
        )
        return correlation_comparison_heatmap_hyperparams


@dataclass(frozen=True)
class PCAJuxtapositionPlotHyperparams(ArtifactHyperparams):
    use_categorical: bool


@dataclass(frozen=True)
class TruncatedSVDJuxtapositionPlotHyperparams(ArtifactHyperparams):
    use_categorical: bool


@dataclass(frozen=True)
class TSNEJuxtapositionPlotHyperparams(ArtifactHyperparams):
    use_categorical: bool
    perplexity: float
    learning_rate: float | str
    max_iter: int
