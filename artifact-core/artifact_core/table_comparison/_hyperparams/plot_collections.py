from dataclasses import dataclass
from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.artifacts.table_comparison.correlations.calculator import (
    CategoricalAssociationType,
    CategoricalAssociationTypeLiteral,
    ContinuousAssociationType,
    ContinuousAssociationTypeLiteral,
)

CorrelationHeatmapsHyperparamsT = TypeVar(
    "CorrelationHeatmapsHyperparamsT", bound="CorrelationHeatmapsHyperparams"
)


@dataclass(frozen=True)
class CorrelationHeatmapsHyperparams(ArtifactHyperparams):
    categorical_association_type: CategoricalAssociationType
    continuous_association_type: ContinuousAssociationType

    @classmethod
    def build(
        cls: type[CorrelationHeatmapsHyperparamsT],
        categorical_association_type: CategoricalAssociationType
        | CategoricalAssociationTypeLiteral,
        continuous_association_type: ContinuousAssociationType | ContinuousAssociationTypeLiteral,
    ) -> CorrelationHeatmapsHyperparamsT:
        if isinstance(categorical_association_type, str):
            categorical_association_type = CategoricalAssociationType[categorical_association_type]
        if isinstance(continuous_association_type, str):
            continuous_association_type = ContinuousAssociationType[continuous_association_type]
        correlation_plot_collection_hyperparams = cls(
            categorical_association_type=categorical_association_type,
            continuous_association_type=continuous_association_type,
        )
        return correlation_plot_collection_hyperparams
