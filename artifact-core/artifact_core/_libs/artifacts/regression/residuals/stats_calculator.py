from collections.abc import Hashable, Mapping, Sequence

import numpy as np
import pandas as pd

from artifact_core._libs.artifacts.regression.residuals.calculator import ResidualCalculator
from artifact_core._libs.tools.calculators.descriptive_stats_calculator import (
    DescriptiveStatistic,
    DescriptiveStatsCalculator,
)


class ResidualStatsCalculator:
    @staticmethod
    def compute_stats(
        true: Mapping[Hashable, float],
        predicted: Mapping[Hashable, float],
        stats: Sequence[DescriptiveStatistic],
    ) -> Mapping[DescriptiveStatistic, float]:
        residuals = ResidualCalculator.compute_residuals(true=true, predicted=predicted)
        return DescriptiveStatsCalculator.compute_dict_stats(
            sr_cts_data=pd.Series(data=residuals), stats=stats
        )

    @staticmethod
    def compute_absolute_error_quantiles(
        true: Mapping[Hashable, float],
        predicted: Mapping[Hashable, float],
        quantiles: Sequence[float],
    ) -> dict[float, float]:
        absolute_errors = ResidualCalculator.compute_absolute_errors(true=true, predicted=predicted)
        return {
            quantile: float(np.quantile(a=absolute_errors, q=quantile)) for quantile in quantiles
        }

    @staticmethod
    def compute_mae_by_bin(
        true: Mapping[Hashable, float], predicted: Mapping[Hashable, float], n_bins: int
    ) -> list[float]:
        if n_bins < 1:
            raise ValueError(f"Expected at least one bin, got {n_bins}.")
        absolute_errors = ResidualCalculator.compute_absolute_errors(true=true, predicted=predicted)
        true_values = np.asarray(list(true.values()), dtype=float)
        inner_edges = np.quantile(a=true_values, q=np.arange(1, n_bins) / n_bins)
        # A value equal to an edge belongs to the lower bin.
        bin_numbers = np.searchsorted(a=inner_edges, v=true_values, side="left")
        return [
            float(absolute_errors[bin_numbers == number].mean())
            if (bin_numbers == number).any()
            else float("nan")
            for number in range(n_bins)
        ]
