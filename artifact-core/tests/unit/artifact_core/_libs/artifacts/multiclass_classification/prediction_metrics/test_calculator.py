from collections.abc import Hashable, Mapping

import numpy as np
import pytest
from artifact_core._libs.artifacts.multiclass_classification.average import ClassAverage
from artifact_core._libs.artifacts.multiclass_classification.prediction_metrics.calculator import (
    ClassPredictionMetric,
    MulticlassPredictionMetric,
    MulticlassPredictionMetricCalculator,
)

TRUE: Mapping[Hashable, int] = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 2}
PREDICTED: Mapping[Hashable, int] = {5: 2, 4: 2, 3: 1, 2: 1, 1: 0, 0: 0}


@pytest.mark.parametrize(
    "metric_type, expected",
    [
        (MulticlassPredictionMetric.ACCURACY, 4 / 6),
        (MulticlassPredictionMetric.BALANCED_ACCURACY, 13 / 18),
        (MulticlassPredictionMetric.MCC, 12 / np.sqrt(528)),
        (MulticlassPredictionMetric.COHEN_KAPPA, 1 / 2),
    ],
)
def test_compute(metric_type: MulticlassPredictionMetric, expected: float) -> None:
    result = MulticlassPredictionMetricCalculator.compute(
        metric_type=metric_type, true=TRUE, predicted=PREDICTED
    )
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "metric_type, average, expected",
    [
        (ClassPredictionMetric.PRECISION, ClassAverage.MACRO, 2 / 3),
        (ClassPredictionMetric.PRECISION, ClassAverage.WEIGHTED, 3 / 4),
        (ClassPredictionMetric.PRECISION, ClassAverage.MICRO, 4 / 6),
        (ClassPredictionMetric.RECALL, ClassAverage.MACRO, 13 / 18),
        (ClassPredictionMetric.RECALL, ClassAverage.WEIGHTED, 4 / 6),
        (ClassPredictionMetric.RECALL, ClassAverage.MICRO, 4 / 6),
        (ClassPredictionMetric.F1, ClassAverage.MACRO, 59 / 90),
        (ClassPredictionMetric.F1, ClassAverage.WEIGHTED, 61 / 90),
        (ClassPredictionMetric.F1, ClassAverage.MICRO, 4 / 6),
    ],
)
def test_compute_average(
    metric_type: ClassPredictionMetric, average: ClassAverage, expected: float
) -> None:
    result = MulticlassPredictionMetricCalculator.compute_average(
        metric_type=metric_type, true=TRUE, predicted=PREDICTED, average=average
    )
    assert result == pytest.approx(expected)


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.UndefinedMetricWarning")
@pytest.mark.parametrize(
    "metric_type, expected",
    [
        (ClassPredictionMetric.PRECISION, {"A": 1, "B": 1 / 2, "C": 1 / 2, "D": 0}),
        (ClassPredictionMetric.RECALL, {"A": 2 / 3, "B": 1 / 2, "C": 1, "D": 0}),
        (ClassPredictionMetric.F1, {"A": 4 / 5, "B": 1 / 2, "C": 2 / 3, "D": 0}),
    ],
)
def test_compute_by_class(metric_type: ClassPredictionMetric, expected: dict[str, float]) -> None:
    result = MulticlassPredictionMetricCalculator.compute_by_class(
        metric_type=metric_type, true=TRUE, predicted=PREDICTED, class_names=["A", "B", "C", "D"]
    )
    assert result == pytest.approx(expected)


@pytest.mark.filterwarnings("error")
def test_compute_balanced_accuracy_with_a_predicted_class_without_items() -> None:
    result = MulticlassPredictionMetricCalculator.compute(
        metric_type=MulticlassPredictionMetric.BALANCED_ACCURACY,
        true={0: 0, 1: 0, 2: 1, 3: 1},
        predicted={0: 0, 1: 2, 2: 1, 3: 1},
    )
    assert result == pytest.approx(3 / 4)


@pytest.mark.filterwarnings("error")
def test_compute_by_class_warns_of_the_computed_metric_only() -> None:
    result = MulticlassPredictionMetricCalculator.compute_by_class(
        metric_type=ClassPredictionMetric.RECALL,
        true={0: 0, 1: 0, 2: 1, 3: 2},
        predicted={0: 0, 1: 1, 2: 1, 3: 1},
        class_names=["A", "B", "C"],
    )
    assert result == pytest.approx({"A": 1 / 2, "B": 1, "C": 0})


def test_compute_n_items_by_class() -> None:
    result = MulticlassPredictionMetricCalculator.compute_n_items_by_class(
        true=TRUE, class_names=["A", "B", "C", "D"]
    )
    assert result == {"A": 3, "B": 2, "C": 1, "D": 0}


def test_compute_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported prediction metric"):
        MulticlassPredictionMetricCalculator.compute(
            metric_type="UNKNOWN",  # type: ignore[arg-type]  # an unsupported value on purpose
            true=TRUE,
            predicted=PREDICTED,
        )


def test_compute_average_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported prediction metric of one class"):
        MulticlassPredictionMetricCalculator.compute_average(
            metric_type="UNKNOWN",  # type: ignore[arg-type]  # an unsupported value on purpose
            true=TRUE,
            predicted=PREDICTED,
            average=ClassAverage.MACRO,
        )


def test_compute_by_class_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported prediction metric of one class"):
        MulticlassPredictionMetricCalculator.compute_by_class(
            metric_type="UNKNOWN",  # type: ignore[arg-type]  # an unsupported value on purpose
            true=TRUE,
            predicted=PREDICTED,
            class_names=["A", "B", "C"],
        )
