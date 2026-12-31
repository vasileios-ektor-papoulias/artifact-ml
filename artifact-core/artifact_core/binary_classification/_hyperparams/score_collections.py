from dataclasses import dataclass
from typing import Sequence, Type, TypeVar, Union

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

ConfusionCountsHyperparamsT = TypeVar(
    "ConfusionCountsHyperparamsT", bound="NormalizedConfusionCountsHyperparams"
)


@dataclass(frozen=True)
class NormalizedConfusionCountsHyperparams(ArtifactHyperparams):
    normalization: ConfusionMatrixNormalizationStrategy

    @classmethod
    def build(
        cls: Type[ConfusionCountsHyperparamsT],
        normalization: Union[
            ConfusionMatrixNormalizationStrategy, ConfusionNormalizationStrategyLiteral
        ],
    ) -> ConfusionCountsHyperparamsT:
        normalization = (
            normalization
            if isinstance(normalization, ConfusionMatrixNormalizationStrategy)
            else ConfusionMatrixNormalizationStrategy[normalization]
        )
        hyperparams = cls(normalization=normalization)
        return hyperparams


GroundTruthProbStatsHyperparamsT = TypeVar(
    "GroundTruthProbStatsHyperparamsT", bound="GroundTruthProbStatsHyperparams"
)


@dataclass(frozen=True)
class GroundTruthProbStatsHyperparams(ArtifactHyperparams):
    stat_types: Sequence[DescriptiveStatistic]

    @classmethod
    def build(
        cls: Type[GroundTruthProbStatsHyperparamsT],
        stat_types: Sequence[Union[DescriptiveStatistic, DescriptiveStatisticLiteral]],
    ) -> GroundTruthProbStatsHyperparamsT:
        ls_resolved = [
            stat_type
            if isinstance(stat_type, DescriptiveStatistic)
            else DescriptiveStatistic[stat_type]
            for stat_type in stat_types
        ]
        hyperparams = cls(stat_types=ls_resolved)
        return hyperparams


BinaryPredictionScoresHyperparamsT = TypeVar(
    "BinaryPredictionScoresHyperparamsT", bound="BinaryPredictionScoresHyperparams"
)


@dataclass(frozen=True)
class BinaryPredictionScoresHyperparams(ArtifactHyperparams):
    metric_types: Sequence[BinaryPredictionMetric]

    @classmethod
    def build(
        cls: Type[BinaryPredictionScoresHyperparamsT],
        metric_types: Sequence[Union[BinaryPredictionMetric, BinaryPredictionMetricLiteral]],
    ) -> BinaryPredictionScoresHyperparamsT:
        ls_resolved = [
            metric_type
            if isinstance(metric_type, BinaryPredictionMetric)
            else BinaryPredictionMetric[metric_type]
            for metric_type in metric_types
        ]
        hyperparams = cls(metric_types=ls_resolved)
        return hyperparams


ScoreStatsBySplitHyperparamsT = TypeVar(
    "ScoreStatsBySplitHyperparamsT", bound="ScoreStatsBySplitHyperparams"
)


@dataclass(frozen=True)
class ScoreStatsBySplitHyperparams(ArtifactHyperparams):
    split_types: Sequence[BinarySampleSplit]

    @classmethod
    def build(
        cls: Type[ScoreStatsBySplitHyperparamsT],
        split_types: Sequence[Union[BinarySampleSplit, BinarySampleSplitLiteral]],
    ) -> ScoreStatsBySplitHyperparamsT:
        ls_resolved = [
            split_type
            if isinstance(split_type, BinarySampleSplit)
            else BinarySampleSplit[split_type]
            for split_type in split_types
        ]
        hyperparams = cls(split_types=ls_resolved)
        return hyperparams


ScoreStatsByStatHyperparamsT = TypeVar(
    "ScoreStatsByStatHyperparamsT", bound="ScoreStatsByStatHyperparams"
)


@dataclass(frozen=True)
class ScoreStatsByStatHyperparams(ArtifactHyperparams):
    stat_types: Sequence[DescriptiveStatistic]

    @classmethod
    def build(
        cls: Type[ScoreStatsByStatHyperparamsT],
        stat_types: Sequence[Union[DescriptiveStatistic, DescriptiveStatisticLiteral]],
    ) -> ScoreStatsByStatHyperparamsT:
        ls_resolved = [
            stat_type
            if isinstance(stat_type, DescriptiveStatistic)
            else DescriptiveStatistic[stat_type]
            for stat_type in stat_types
        ]
        hyperparams = cls(stat_types=ls_resolved)
        return hyperparams


ThresholdVariationScoresHyperparamsT = TypeVar(
    "ThresholdVariationScoresHyperparamsT", bound="ThresholdVariationScoresHyperparams"
)


@dataclass(frozen=True)
class ThresholdVariationScoresHyperparams(ArtifactHyperparams):
    metric_types: Sequence[ThresholdVariationMetric]

    @classmethod
    def build(
        cls: Type[ThresholdVariationScoresHyperparamsT],
        metric_types: Sequence[Union[ThresholdVariationMetric, ThresholdVariationMetricLiteral]],
    ) -> ThresholdVariationScoresHyperparamsT:
        ls_resolved = [
            metric_type
            if isinstance(metric_type, ThresholdVariationMetric)
            else ThresholdVariationMetric[metric_type]
            for metric_type in metric_types
        ]
        hyperparams = cls(metric_types=ls_resolved)
        return hyperparams
