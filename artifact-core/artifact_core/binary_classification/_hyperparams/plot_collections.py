from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.artifacts.binary_classification.confusion.calculator import (
    ConfusionMatrixNormalizationStrategy,
)
from artifact_core._libs.artifacts.binary_classification.confusion.normalizer import (
    ConfusionNormalizationStrategyLiteral,
)
from artifact_core._libs.artifacts.binary_classification.score_distribution.partitioner import (
    BinarySampleSplit,
    BinarySampleSplitLiteral,
)
from artifact_core._libs.artifacts.binary_classification.threshold_variation.plotter import (
    ThresholdVariationCurveType,
    ThresholdVariationCurveTypeLiteral,
)


@dataclass(frozen=True)
class ConfusionMatrixPlotCollectionHyperparams(ArtifactHyperparams):
    normalization_types: Sequence[ConfusionMatrixNormalizationStrategy]

    @classmethod
    def build(
        cls,
        normalization_types: Sequence[
            ConfusionMatrixNormalizationStrategy | ConfusionNormalizationStrategyLiteral
        ],
    ) -> Self:
        normalization_types_resolved = [
            normalization_type
            if isinstance(normalization_type, ConfusionMatrixNormalizationStrategy)
            else ConfusionMatrixNormalizationStrategy[normalization_type]
            for normalization_type in normalization_types
        ]
        hyperparams = cls(normalization_types=normalization_types_resolved)
        return hyperparams


@dataclass(frozen=True)
class ScoreDistributionPlotsHyperparams(ArtifactHyperparams):
    split_types: Sequence[BinarySampleSplit]

    @classmethod
    def build(
        cls,
        split_types: Sequence[BinarySampleSplit | BinarySampleSplitLiteral],
    ) -> Self:
        ls_resolved = [
            split_type
            if isinstance(split_type, BinarySampleSplit)
            else BinarySampleSplit[split_type]
            for split_type in split_types
        ]
        hyperparams = cls(split_types=ls_resolved)
        return hyperparams


@dataclass(frozen=True)
class ThresholdVariationCurvesHyperparams(ArtifactHyperparams):
    curve_types: Sequence[ThresholdVariationCurveType]

    @classmethod
    def build(
        cls,
        curve_types: Sequence[ThresholdVariationCurveType | ThresholdVariationCurveTypeLiteral],
    ) -> Self:
        ls_resolved = [
            curve_type
            if isinstance(curve_type, ThresholdVariationCurveType)
            else ThresholdVariationCurveType[curve_type]
            for curve_type in curve_types
        ]
        hyperparams = cls(curve_types=ls_resolved)
        return hyperparams
