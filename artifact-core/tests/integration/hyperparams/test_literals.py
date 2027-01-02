from enum import Enum
from typing import Any, get_args

import pytest
from artifact_core._libs.artifacts.binary_classification.prediction_metrics.calculator import (
    BinaryPredictionMetric,
    BinaryPredictionMetricLiteral,
)
from artifact_core._libs.artifacts.binary_classification.score_distribution.partitioner import (
    BinarySampleSplit,
    BinarySampleSplitLiteral,
)
from artifact_core._libs.artifacts.binary_classification.threshold_variation.curves import (
    ThresholdVariationCurveType,
    ThresholdVariationCurveTypeLiteral,
)
from artifact_core._libs.artifacts.multiclass_classification.average import (
    ClassAverage,
    ClassAverageLiteral,
)
from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
    ConfusionNormalizationStrategyLiteral,
)
from artifact_core._libs.artifacts.shared.threshold_variation.calculator import (
    ThresholdVariationMetric,
    ThresholdVariationMetricLiteral,
)
from artifact_core._libs.artifacts.table_comparison.correlations.calculator import (
    CategoricalAssociationType,
    CategoricalAssociationTypeLiteral,
    ContinuousAssociationType,
    ContinuousAssociationTypeLiteral,
)
from artifact_core._libs.tools.calculators.descriptive_stats_calculator import (
    DescriptiveStatistic,
    DescriptiveStatisticLiteral,
)
from artifact_core._libs.tools.calculators.vector_distance_calculator import (
    VectorDistanceMetric,
    VectorDistanceMetricLiteral,
)


@pytest.mark.parametrize(
    "literal, enum_class",
    [
        (BinaryPredictionMetricLiteral, BinaryPredictionMetric),
        (BinarySampleSplitLiteral, BinarySampleSplit),
        (ThresholdVariationCurveTypeLiteral, ThresholdVariationCurveType),
        (ClassAverageLiteral, ClassAverage),
        (ConfusionNormalizationStrategyLiteral, ConfusionMatrixNormalizationStrategy),
        (ThresholdVariationMetricLiteral, ThresholdVariationMetric),
        (CategoricalAssociationTypeLiteral, CategoricalAssociationType),
        (ContinuousAssociationTypeLiteral, ContinuousAssociationType),
        (DescriptiveStatisticLiteral, DescriptiveStatistic),
        (VectorDistanceMetricLiteral, VectorDistanceMetric),
    ],
)
def test_literal_holds_the_names_of_the_enum(literal: Any, enum_class: type[Enum]) -> None:
    assert set(get_args(literal)) == set(enum_class.__members__)
