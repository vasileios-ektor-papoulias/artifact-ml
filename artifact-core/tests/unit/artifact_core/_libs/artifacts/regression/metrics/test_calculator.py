from collections.abc import Hashable, Mapping
from math import isnan, nan, sqrt
from typing import Any

import pytest
from artifact_core._libs.artifacts.regression.metrics.calculator import (
    RegressionMetric,
    RegressionMetricCalculator,
)


@pytest.mark.parametrize(
    "metric_type, expected",
    [
        (RegressionMetric.MAE, 1),
        (RegressionMetric.MSE, 1.5),
        (RegressionMetric.RMSE, sqrt(1.5)),
        (RegressionMetric.MEDIAN_ABSOLUTE_ERROR, 1),
        (RegressionMetric.MAX_ERROR, 2),
        (RegressionMetric.MEAN_ERROR, -0.5),
        (RegressionMetric.R2, 0.4),
        (RegressionMetric.EXPLAINED_VARIANCE, 0.5),
        (RegressionMetric.MAPE, 0.4125),
        (RegressionMetric.PEARSON_CORRELATION, 11 / sqrt(170)),
        (RegressionMetric.SPEARMAN_CORRELATION, 4.5 / sqrt(22.5)),
    ],
)
def test_compute(
    true: Mapping[Hashable, float],
    predicted: Mapping[Hashable, float],
    metric_type: RegressionMetric,
    expected: float,
) -> None:
    score = RegressionMetricCalculator.compute(
        metric_type=metric_type, true=true, predicted=predicted
    )
    assert type(score) is float
    assert score == pytest.approx(expected)


@pytest.mark.parametrize(
    "metric_type, expected",
    [
        (RegressionMetric.MAE, 2),
        (RegressionMetric.MAPE, 2 / 3),
        (RegressionMetric.R2, nan),
        (RegressionMetric.EXPLAINED_VARIANCE, nan),
        (RegressionMetric.PEARSON_CORRELATION, nan),
        (RegressionMetric.SPEARMAN_CORRELATION, nan),
    ],
)
@pytest.mark.parametrize("predicted", [{0: 1.0, 1: 5.0}, {0: 5.0, 1: 5.0}])
def test_compute_with_constant_target(
    metric_type: RegressionMetric, predicted: Mapping[Hashable, float], expected: float
) -> None:
    score = RegressionMetricCalculator.compute(
        metric_type=metric_type, true={0: 3.0, 1: 3.0}, predicted=predicted
    )
    assert score == pytest.approx(expected, nan_ok=True)


@pytest.mark.parametrize(
    "metric_type, expected",
    [
        (RegressionMetric.R2, 0),
        (RegressionMetric.EXPLAINED_VARIANCE, 0),
        (RegressionMetric.PEARSON_CORRELATION, nan),
        (RegressionMetric.SPEARMAN_CORRELATION, nan),
    ],
)
def test_compute_with_constant_predictions(metric_type: RegressionMetric, expected: float) -> None:
    score = RegressionMetricCalculator.compute(
        metric_type=metric_type, true={0: 1.0, 1: 3.0}, predicted={0: 2.0, 1: 2.0}
    )
    assert score == pytest.approx(expected, nan_ok=True)


@pytest.mark.parametrize(
    "metric_type, expected", [(RegressionMetric.MAPE, nan), (RegressionMetric.MAE, 0.5)]
)
def test_compute_with_zero_true_value(metric_type: RegressionMetric, expected: float) -> None:
    score = RegressionMetricCalculator.compute(
        metric_type=metric_type, true={0: 0.0, 1: 2.0}, predicted={0: 0.0, 1: 1.0}
    )
    assert score == pytest.approx(expected, nan_ok=True)


def test_compute_raises() -> None:
    metric_type: Any = "mae"  # no metric: a wrong type on purpose
    with pytest.raises(ValueError, match="Unsupported regression metric: mae"):
        RegressionMetricCalculator.compute(
            metric_type=metric_type, true={0: 1.0}, predicted={0: 1.0}
        )


def test_compute_mape_of_tiny_true_value() -> None:
    score = RegressionMetricCalculator.compute(
        metric_type=RegressionMetric.MAPE, true={0: 1e-20, 1: 1.0}, predicted={0: 2e-20, 1: 2.0}
    )
    assert score == pytest.approx(1)


@pytest.mark.parametrize("scale", [1e-200, 1e-160, 1e160, 1e300])
@pytest.mark.parametrize(
    "metric_type, expected",
    [(RegressionMetric.R2, 0.4), (RegressionMetric.EXPLAINED_VARIANCE, 0.5)],
)
def test_compute_share_explained_with_extreme_values(
    true: Mapping[Hashable, float],
    predicted: Mapping[Hashable, float],
    scale: float,
    metric_type: RegressionMetric,
    expected: float,
) -> None:
    score = RegressionMetricCalculator.compute(
        metric_type=metric_type,
        true={identifier: value * scale for identifier, value in true.items()},
        predicted={identifier: value * scale for identifier, value in predicted.items()},
    )
    assert score == pytest.approx(expected)


@pytest.mark.parametrize("scale", [1e-200, 1e-160, 1e160, 1e300])
def test_compute_rmse_with_extreme_values(
    true: Mapping[Hashable, float], predicted: Mapping[Hashable, float], scale: float
) -> None:
    score = RegressionMetricCalculator.compute(
        metric_type=RegressionMetric.RMSE,
        true={identifier: value * scale for identifier, value in true.items()},
        predicted={identifier: value * scale for identifier, value in predicted.items()},
    )
    assert score / scale == pytest.approx(sqrt(1.5))


def test_compute_rmse_without_errors() -> None:
    score = RegressionMetricCalculator.compute(
        metric_type=RegressionMetric.RMSE, true={0: 1.0, 1: 2.0}, predicted={0: 1.0, 1: 2.0}
    )
    assert score == 0


@pytest.mark.parametrize(
    "metric_type",
    [
        RegressionMetric.R2,
        RegressionMetric.EXPLAINED_VARIANCE,
        RegressionMetric.PEARSON_CORRELATION,
    ],
)
def test_compute_with_target_constant_but_for_rounding(metric_type: RegressionMetric) -> None:
    score = RegressionMetricCalculator.compute(
        metric_type=metric_type, true={0: 0.1 + 0.2, 1: 0.3, 2: 0.3}, predicted={0: 1, 1: 2, 2: 4}
    )
    assert isnan(score)
