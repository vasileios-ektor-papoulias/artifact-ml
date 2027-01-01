from collections.abc import Hashable, Mapping

import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.multiclass_classification.average import ClassAverage
from artifact_core._libs.artifacts.multiclass_classification.one_vs_rest.metric_calculator import (
    OneVsRestMetricCalculator,
)
from artifact_core._libs.artifacts.shared.threshold_variation.calculator import (
    ThresholdVariationMetric,
)


@pytest.mark.parametrize(
    "metric_type, average, expected",
    [
        (ThresholdVariationMetric.ROC_AUC, ClassAverage.MACRO, 29 / 36),
        (ThresholdVariationMetric.ROC_AUC, ClassAverage.WEIGHTED, 19 / 24),
        (ThresholdVariationMetric.ROC_AUC, ClassAverage.MICRO, 57 / 64),
        (ThresholdVariationMetric.PR_AUC, ClassAverage.MACRO, 7 / 9),
        (ThresholdVariationMetric.PR_AUC, ClassAverage.WEIGHTED, 19 / 24),
        (ThresholdVariationMetric.PR_AUC, ClassAverage.MICRO, 37 / 48),
    ],
)
def test_compute_average(
    true: Mapping[Hashable, int],
    probs: Mapping[Hashable, Array],
    metric_type: ThresholdVariationMetric,
    average: ClassAverage,
    expected: float,
) -> None:
    result = OneVsRestMetricCalculator.compute_average(
        metric_type=metric_type, true=true, probs=probs, n_classes=3, average=average
    )
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("metric_type", list(ThresholdVariationMetric))
@pytest.mark.parametrize(
    "average, expected",
    [(ClassAverage.MACRO, np.nan), (ClassAverage.WEIGHTED, 1), (ClassAverage.MICRO, 1)],
)
def test_compute_average_with_a_class_without_items(
    metric_type: ThresholdVariationMetric, average: ClassAverage, expected: float
) -> None:
    result = OneVsRestMetricCalculator.compute_average(
        metric_type=metric_type,
        true={0: 0, 1: 1},
        probs={0: np.array([0.8, 0.1, 0.1]), 1: np.array([0.1, 0.8, 0.1])},
        n_classes=3,
        average=average,
    )
    assert result == pytest.approx(expected, nan_ok=True)


@pytest.mark.parametrize(
    "metric_type, expected",
    [
        (ThresholdVariationMetric.ROC_AUC, {"A": 3 / 4, "B": 2 / 3, "C": 1, "D": np.nan}),
        (ThresholdVariationMetric.PR_AUC, {"A": 5 / 6, "B": 1 / 2, "C": 1, "D": np.nan}),
    ],
)
def test_compute_by_class(
    true: Mapping[Hashable, int],
    probs: Mapping[Hashable, Array],
    metric_type: ThresholdVariationMetric,
    expected: dict[str, float],
) -> None:
    result = OneVsRestMetricCalculator.compute_by_class(
        metric_type=metric_type,
        true=true,
        probs={identifier: np.append(arr_probs, 0.0) for identifier, arr_probs in probs.items()},
        class_names=["A", "B", "C", "D"],
    )
    assert result == pytest.approx(expected, nan_ok=True)


def test_compute_average_raises(
    true: Mapping[Hashable, int],
    probs: Mapping[Hashable, Array],
) -> None:
    with pytest.raises(ValueError, match="Unsupported average over the classes"):
        OneVsRestMetricCalculator.compute_average(
            metric_type=ThresholdVariationMetric.ROC_AUC,
            true=true,
            probs=probs,
            n_classes=3,
            average="UNKNOWN",  # type: ignore[arg-type]  # an unsupported value on purpose
        )
