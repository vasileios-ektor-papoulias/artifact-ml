from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.linalg import LinAlgError
from scipy.stats import gaussian_kde

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.array_stacker import ArrayStacker


class PDFCalculator:
    _n_columns = 4

    @classmethod
    def compute(cls, seq_samples: Sequence[pd.Series], n_bins: int) -> Array:
        return ArrayStacker.stack(
            number_to_array={
                series: cls._compute_bins(sr_data=sr_data, n_bins=n_bins)
                for series, sr_data in enumerate(seq_samples)
            },
            n_columns=cls._n_columns,
        )

    @classmethod
    def _compute_bins(cls, sr_data: pd.Series, n_bins: int) -> Array:
        values = sr_data.dropna().to_numpy(dtype=float)
        if values.size == 0:
            return np.empty(shape=(0, cls._n_columns))
        density, edges = np.histogram(a=values, bins=n_bins, density=True)
        left_edges, right_edges = edges[:-1], edges[1:]
        smoothed_density = cls._compute_smoothed_density(
            values=values, points=(left_edges + right_edges) / 2
        )
        return np.column_stack([left_edges, right_edges, density, smoothed_density])

    @staticmethod
    def _compute_smoothed_density(values: Array, points: Array) -> Array:
        # A smoothed density needs values that differ.
        if values.min() == values.max():
            return np.full(shape=len(points), fill_value=np.nan)
        try:
            return gaussian_kde(dataset=values).evaluate(points=points)
        except LinAlgError:
            return np.full(shape=len(points), fill_value=np.nan)
