from dataclasses import dataclass
from typing import Self

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.artifacts.table_comparison.correlations.calculator import (
    CategoricalAssociationType,
    CategoricalAssociationTypeLiteral,
    ContinuousAssociationType,
    ContinuousAssociationTypeLiteral,
)
from artifact_core._libs.tools.calculators.vector_distance_calculator import (
    VectorDistanceMetric,
    VectorDistanceMetricLiteral,
)
from artifact_core._utils.enums.enum_resolver import EnumResolver


@dataclass(frozen=True)
class CorrelationDistanceScoreHyperparams(ArtifactHyperparams):
    categorical_association_type: CategoricalAssociationType
    continuous_association_type: ContinuousAssociationType
    vector_distance_metric: VectorDistanceMetric

    @classmethod
    def build(
        cls,
        categorical_association_type: CategoricalAssociationType
        | CategoricalAssociationTypeLiteral,
        continuous_association_type: ContinuousAssociationType | ContinuousAssociationTypeLiteral,
        vector_distance_metric: VectorDistanceMetric | VectorDistanceMetricLiteral,
    ) -> Self:
        categorical_association_type = EnumResolver.resolve(
            value=categorical_association_type, enum_class=CategoricalAssociationType
        )
        continuous_association_type = EnumResolver.resolve(
            value=continuous_association_type, enum_class=ContinuousAssociationType
        )
        vector_distance_metric = EnumResolver.resolve(
            value=vector_distance_metric, enum_class=VectorDistanceMetric
        )
        correlation_comparison_heatmap_hyperparams = cls(
            categorical_association_type=categorical_association_type,
            continuous_association_type=continuous_association_type,
            vector_distance_metric=vector_distance_metric,
        )
        return correlation_comparison_heatmap_hyperparams
