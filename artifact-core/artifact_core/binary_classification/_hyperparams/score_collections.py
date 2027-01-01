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
from artifact_core._libs.artifacts.binary_classification.prediction_metrics.calculator import (
    BinaryPredictionMetric,
    BinaryPredictionMetricLiteral,
)
from artifact_core._libs.artifacts.binary_classification.score_distribution.calculator import (
    BinarySampleSplit,
)
from artifact_core._libs.artifacts.binary_classification.score_distribution.partitioner import (
    BinarySampleSplitLiteral,
)
from artifact_core._libs.artifacts.binary_classification.threshold_variation.calculator import (
    ThresholdVariationMetric,
    ThresholdVariationMetricLiteral,
)
from artifact_core._libs.tools.calculators.descriptive_stats_calculator import (
    DescriptiveStatistic,
    DescriptiveStatisticLiteral,
)


@dataclass(frozen=True)
class NormalizedConfusionCountsHyperparams(ArtifactHyperparams):
    normalization: ConfusionMatrixNormalizationStrategy

    @classmethod
    def build(
        cls,
        normalization: ConfusionMatrixNormalizationStrategy | ConfusionNormalizationStrategyLiteral,
    ) -> Self:
        normalization = (
            normalization
            if isinstance(normalization, ConfusionMatrixNormalizationStrategy)
            else ConfusionMatrixNormalizationStrategy[normalization]
        )
        hyperparams = cls(normalization=normalization)
        return hyperparams


@dataclass(frozen=True)
class GroundTruthProbStatsHyperparams(ArtifactHyperparams):
    stat_types: Sequence[DescriptiveStatistic]

    @classmethod
    def build(
        cls,
        stat_types: Sequence[DescriptiveStatistic | DescriptiveStatisticLiteral],
    ) -> Self:
        ls_resolved = [
            stat_type
            if isinstance(stat_type, DescriptiveStatistic)
            else DescriptiveStatistic[stat_type]
            for stat_type in stat_types
        ]
        hyperparams = cls(stat_types=ls_resolved)
        return hyperparams


@dataclass(frozen=True)
class BinaryPredictionScoresHyperparams(ArtifactHyperparams):
    metric_types: Sequence[BinaryPredictionMetric]

    @classmethod
    def build(
        cls,
        metric_types: Sequence[BinaryPredictionMetric | BinaryPredictionMetricLiteral],
    ) -> Self:
        ls_resolved = [
            metric_type
            if isinstance(metric_type, BinaryPredictionMetric)
            else BinaryPredictionMetric[metric_type]
            for metric_type in metric_types
        ]
        hyperparams = cls(metric_types=ls_resolved)
        return hyperparams


@dataclass(frozen=True)
class ScoreStatsBySplitHyperparams(ArtifactHyperparams):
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
class ScoreStatsByStatHyperparams(ArtifactHyperparams):
    stat_types: Sequence[DescriptiveStatistic]

    @classmethod
    def build(
        cls,
        stat_types: Sequence[DescriptiveStatistic | DescriptiveStatisticLiteral],
    ) -> Self:
        ls_resolved = [
            stat_type
            if isinstance(stat_type, DescriptiveStatistic)
            else DescriptiveStatistic[stat_type]
            for stat_type in stat_types
        ]
        hyperparams = cls(stat_types=ls_resolved)
        return hyperparams


@dataclass(frozen=True)
class ThresholdVariationScoresHyperparams(ArtifactHyperparams):
    metric_types: Sequence[ThresholdVariationMetric]

    @classmethod
    def build(
        cls,
        metric_types: Sequence[ThresholdVariationMetric | ThresholdVariationMetricLiteral],
    ) -> Self:
        ls_resolved = [
            metric_type
            if isinstance(metric_type, ThresholdVariationMetric)
            else ThresholdVariationMetric[metric_type]
            for metric_type in metric_types
        ]
        hyperparams = cls(metric_types=ls_resolved)
        return hyperparams
