from dataclasses import dataclass
from typing import Sequence, Type, TypeVar, Union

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

ConfusionMatrixPlotCollectionHyperparamsT = TypeVar(
    "ConfusionMatrixPlotCollectionHyperparamsT", bound="ConfusionMatrixPlotCollectionHyperparams"
)


@dataclass(frozen=True)
class ConfusionMatrixPlotCollectionHyperparams(ArtifactHyperparams):
    normalization_types: Sequence[ConfusionMatrixNormalizationStrategy]

    @classmethod
    def build(
        cls: Type[ConfusionMatrixPlotCollectionHyperparamsT],
        normalization_types: Sequence[
            Union[ConfusionMatrixNormalizationStrategy, ConfusionNormalizationStrategyLiteral]
        ],
    ) -> ConfusionMatrixPlotCollectionHyperparamsT:
        normalization_types_resolved = [
            normalization_type
            if isinstance(normalization_type, ConfusionMatrixNormalizationStrategy)
            else ConfusionMatrixNormalizationStrategy[normalization_type]
            for normalization_type in normalization_types
        ]
        hyperparams = cls(normalization_types=normalization_types_resolved)
        return hyperparams


ScoreDistributionPlotsHyperparamsT = TypeVar(
    "ScoreDistributionPlotsHyperparamsT", bound="ScoreDistributionPlotsHyperparams"
)


@dataclass(frozen=True)
class ScoreDistributionPlotsHyperparams(ArtifactHyperparams):
    split_types: Sequence[BinarySampleSplit]

    @classmethod
    def build(
        cls: Type[ScoreDistributionPlotsHyperparamsT],
        split_types: Sequence[Union[BinarySampleSplit, BinarySampleSplitLiteral]],
    ) -> ScoreDistributionPlotsHyperparamsT:
        ls_resolved = [
            split_type
            if isinstance(split_type, BinarySampleSplit)
            else BinarySampleSplit[split_type]
            for split_type in split_types
        ]
        hyperparams = cls(split_types=ls_resolved)
        return hyperparams


ThresholdVariationCurvesHyperparamsT = TypeVar(
    "ThresholdVariationCurvesHyperparamsT", bound="ThresholdVariationCurvesHyperparams"
)


@dataclass(frozen=True)
class ThresholdVariationCurvesHyperparams(ArtifactHyperparams):
    curve_types: Sequence[ThresholdVariationCurveType]

    @classmethod
    def build(
        cls: Type[ThresholdVariationCurvesHyperparamsT],
        curve_types: Sequence[
            Union[ThresholdVariationCurveType, ThresholdVariationCurveTypeLiteral]
        ],
    ) -> ThresholdVariationCurvesHyperparamsT:
        ls_resolved = [
            curve_type
            if isinstance(curve_type, ThresholdVariationCurveType)
            else ThresholdVariationCurveType[curve_type]
            for curve_type in curve_types
        ]
        hyperparams = cls(curve_types=ls_resolved)
        return hyperparams
