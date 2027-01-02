from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.linalg import LinAlgError
from scipy.stats import gaussian_kde

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.array_stacker import ArrayStacker
from artifact_core._libs.tools.calculators.spread_calculator import SpreadCalculator


class PDFCalculator:
    _n_curve_points = 200

    @classmethod
    def compute(
        cls, seq_samples: Sequence[pd.Series], n_bins: int, magnitude: float | None = None
    ) -> Array:
        return ArrayStacker.stack(
            number_to_array={
                series: cls._compute_bins_with_smoothed_density(
                    sr_data=sr_data, n_bins=n_bins, magnitude=magnitude
                )
                for series, sr_data in enumerate(seq_samples)
            },
            n_columns=4,
        )

    @classmethod
    def compute_bins(cls, seq_samples: Sequence[pd.Series], n_bins: int) -> Array:
        return ArrayStacker.stack(
            number_to_array={
                series: cls._compute_bins(
                    values=cls._get_finite_values(sr_data=sr_data), n_bins=n_bins
                )
                for series, sr_data in enumerate(seq_samples)
            },
            n_columns=3,
        )

    @classmethod
    def compute_curves(
        cls, seq_samples: Sequence[pd.Series], magnitude: float | None = None
    ) -> Array:
        return ArrayStacker.stack(
            number_to_array={
                series: cls._compute_curve(
                    values=cls._get_finite_values(sr_data=sr_data), magnitude=magnitude
                )
                for series, sr_data in enumerate(seq_samples)
            },
            n_columns=2,
        )

    @classmethod
    def _compute_bins_with_smoothed_density(
        cls, sr_data: pd.Series, n_bins: int, magnitude: float | None
    ) -> Array:
        values = cls._get_finite_values(sr_data=sr_data)
        arr_bins = cls._compute_bins(values=values, n_bins=n_bins, magnitude=magnitude)
        smoothed_density = cls._compute_smoothed_density(
            values=values, points=arr_bins[:, :2].mean(axis=1), magnitude=magnitude
        )
        return np.column_stack([arr_bins, smoothed_density])

    @classmethod
    def _compute_bins(cls, values: Array, n_bins: int, magnitude: float | None = None) -> Array:
        if values.size == 0:
            return np.empty(shape=(0, 3))
        value_range = None
        if SpreadCalculator.is_constant(values=values, magnitude=magnitude):
            # Values this close leave no room for the edges of bins between them.
            values = np.full_like(a=values, fill_value=values[0])
            value_range = cls._get_range_around(value=float(values[0]))
        density, edges = np.histogram(a=values, bins=n_bins, range=value_range, density=True)
        return np.column_stack([edges[:-1], edges[1:], density])

    @classmethod
    def _compute_curve(cls, values: Array, magnitude: float | None) -> Array:
        if values.size == 0:
            return np.empty(shape=(0, 2))
        points = np.linspace(start=values.min(), stop=values.max(), num=cls._n_curve_points)
        smoothed_density = cls._compute_smoothed_density(
            values=values, points=points, magnitude=magnitude
        )
        return np.column_stack([points, smoothed_density])

    @classmethod
    def _compute_smoothed_density(
        cls, values: Array, points: Array, magnitude: float | None
    ) -> Array:
        # A smoothed density needs values that differ.
        if values.size == 0 or SpreadCalculator.is_constant(values=values, magnitude=magnitude):
            return np.full(shape=len(points), fill_value=np.nan)
        # Scaled, as the squares of tiny and of huge numbers leave the range of a float.
        scale = np.abs(values).max()
        try:
            return gaussian_kde(dataset=values / scale).evaluate(points=points / scale) / scale
        except LinAlgError:
            return np.full(shape=len(points), fill_value=np.nan)

    @staticmethod
    def _get_range_around(value: float) -> tuple[float, float]:
        half_width = max(0.5, SpreadCalculator.compute_rounding_error(magnitude=abs(value)))
        return value - half_width, value + half_width

    @staticmethod
    def _get_finite_values(sr_data: pd.Series) -> Array:
        values = sr_data.to_numpy(dtype=float, na_value=np.nan)
        return values[np.isfinite(values)]
