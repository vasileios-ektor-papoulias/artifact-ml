from collections.abc import Hashable, Mapping
from math import nan

import pytest
from artifact_core._libs.artifacts.regression.residuals.stats_calculator import (
    ResidualStatsCalculator,
)
from artifact_core._libs.tools.calculators.descriptive_stats_calculator import DescriptiveStatistic


def test_compute_stats(true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]) -> None:
    stats = ResidualStatsCalculator.compute_stats(
        true=true, predicted=predicted, stats=list(DescriptiveStatistic)
    )
    assert stats == pytest.approx(
        {
            DescriptiveStatistic.MEAN: -0.5,
            DescriptiveStatistic.STD: (5 / 3) ** 0.5,
            DescriptiveStatistic.VARIANCE: 5 / 3,
            DescriptiveStatistic.MEDIAN: -0.5,
            DescriptiveStatistic.Q1: -1.25,
            DescriptiveStatistic.Q3: 0.25,
            DescriptiveStatistic.MIN: -2,
            DescriptiveStatistic.MAX: 1,
        }
    )


def test_compute_absolute_error_quantiles(
    true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
) -> None:
    quantiles = ResidualStatsCalculator.compute_absolute_error_quantiles(
        true=true, predicted=predicted, quantiles=[0, 0.5, 0.9, 1]
    )
    assert quantiles == pytest.approx({0: 0, 0.5: 1, 0.9: 1.7, 1: 2})


def test_compute_absolute_error_quantiles_raises(
    true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
) -> None:
    with pytest.raises(ValueError, match="Quantiles must be in the range"):
        ResidualStatsCalculator.compute_absolute_error_quantiles(
            true=true, predicted=predicted, quantiles=[90]
        )


@pytest.mark.parametrize("n_bins, expected", [(1, [1]), (2, [0.5, 1.5]), (4, [1, 0, 1, 2])])
def test_compute_mae_by_bin(
    true: Mapping[Hashable, float],
    predicted: Mapping[Hashable, float],
    n_bins: int,
    expected: list[float],
) -> None:
    ls_mae = ResidualStatsCalculator.compute_mae_by_bin(
        true=true, predicted=predicted, n_bins=n_bins
    )
    assert ls_mae == pytest.approx(expected)


def test_compute_mae_by_bin_with_repeated_values() -> None:
    ls_mae = ResidualStatsCalculator.compute_mae_by_bin(
        true={0: 1.0, 1: 1.0, 2: 1.0, 3: 2.0}, predicted={0: 2.0, 1: 2.0, 2: 2.0, 3: 5.0}, n_bins=3
    )
    assert ls_mae == pytest.approx([1, nan, 3], nan_ok=True)


@pytest.mark.parametrize("n_bins", [0, -1])
def test_compute_mae_by_bin_raises(
    true: Mapping[Hashable, float], predicted: Mapping[Hashable, float], n_bins: int
) -> None:
    with pytest.raises(ValueError, match="Expected at least one bin"):
        ResidualStatsCalculator.compute_mae_by_bin(true=true, predicted=predicted, n_bins=n_bins)
