from dataclasses import dataclass
from typing import Type, TypeVar, Union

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

PairwiseCorrelationDistanceHyperparamsT = TypeVar(
    "PairwiseCorrelationDistanceHyperparamsT", bound="CorrelationDistanceScoreHyperparams"
)


@dataclass(frozen=True)
class CorrelationDistanceScoreHyperparams(ArtifactHyperparams):
    categorical_association_type: CategoricalAssociationType
    continuous_association_type: ContinuousAssociationType
    vector_distance_metric: VectorDistanceMetric

    @classmethod
    def build(
        cls: Type[PairwiseCorrelationDistanceHyperparamsT],
        categorical_association_type: Union[
            CategoricalAssociationType, CategoricalAssociationTypeLiteral
        ],
        continuous_association_type: Union[
            ContinuousAssociationType, ContinuousAssociationTypeLiteral
        ],
        vector_distance_metric: Union[VectorDistanceMetric, VectorDistanceMetricLiteral],
    ) -> PairwiseCorrelationDistanceHyperparamsT:
        if isinstance(categorical_association_type, str):
            categorical_association_type = CategoricalAssociationType[categorical_association_type]
        if isinstance(continuous_association_type, str):
            continuous_association_type = ContinuousAssociationType[continuous_association_type]
        if isinstance(vector_distance_metric, str):
            vector_distance_metric = VectorDistanceMetric[vector_distance_metric]
        correlation_comparison_heatmap_hyperparams = cls(
            categorical_association_type=categorical_association_type,
            continuous_association_type=continuous_association_type,
            vector_distance_metric=vector_distance_metric,
        )
        return correlation_comparison_heatmap_hyperparams


@dataclass(frozen=True)
class MeanJSDistanceScoreHyperparams(ArtifactHyperparams):
    n_bins_cts_histogram: int
    categorical_only: bool
