from collections.abc import Callable, Hashable, Mapping
from enum import Enum

import numpy as np
from scipy.stats import pearsonr, rankdata
from sklearn.metrics import (
    max_error,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
)

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.spread_calculator import SpreadCalculator
from artifact_core._utils.collections.map_aligner import MapAligner

MetricFunction = Callable[..., float | Array]


class RegressionMetric(Enum):
    MAE = "mae"
    MSE = "mse"
    RMSE = "rmse"
    MEDIAN_ABSOLUTE_ERROR = "median_absolute_error"
    MAX_ERROR = "max_error"
    MEAN_ERROR = "mean_error"
    R2 = "r2"
    EXPLAINED_VARIANCE = "explained_variance"
    MAPE = "mape"
    PEARSON_CORRELATION = "pearson_correlation"
    SPEARMAN_CORRELATION = "spearman_correlation"


class RegressionMetricCalculator:
    @classmethod
    def compute(
        cls,
        metric_type: RegressionMetric,
        true: Mapping[Hashable, float],
        predicted: Mapping[Hashable, float],
    ) -> float:
        _, true_values, predicted_values = MapAligner.align(left=true, right=predicted)
        metric_function = cls._get_metric_function(metric_type=metric_type)
        return float(
            metric_function(
                y_true=np.asarray(true_values, dtype=float),
                y_pred=np.asarray(predicted_values, dtype=float),
            )
        )

    @classmethod
    def _get_metric_function(cls, metric_type: RegressionMetric) -> MetricFunction:
        dict_functions: dict[RegressionMetric, MetricFunction] = {
            RegressionMetric.MAE: mean_absolute_error,
            RegressionMetric.MSE: mean_squared_error,
            RegressionMetric.RMSE: cls._compute_rmse,
            RegressionMetric.MEDIAN_ABSOLUTE_ERROR: median_absolute_error,
            RegressionMetric.MAX_ERROR: max_error,
            RegressionMetric.MEAN_ERROR: cls._compute_mean_error,
            RegressionMetric.R2: cls._compute_r2,
            RegressionMetric.EXPLAINED_VARIANCE: cls._compute_explained_variance,
            RegressionMetric.MAPE: cls._compute_mape,
            RegressionMetric.PEARSON_CORRELATION: cls._compute_pearson_correlation,
            RegressionMetric.SPEARMAN_CORRELATION: cls._compute_spearman_correlation,
        }
        if metric_type not in dict_functions:
            raise ValueError(f"Unsupported regression metric: {metric_type}")
        return dict_functions[metric_type]

    @classmethod
    def _compute_rmse(cls, y_true: Array, y_pred: Array) -> float:
        return cls._compute_root_mean_square(values=y_true - y_pred)

    @staticmethod
    def _compute_mean_error(y_true: Array, y_pred: Array) -> float:
        return float(np.mean(y_true - y_pred))

    @classmethod
    def _compute_r2(cls, y_true: Array, y_pred: Array) -> float:
        return cls._compute_share_explained(y_true=y_true, errors=y_true - y_pred)

    @classmethod
    def _compute_explained_variance(cls, y_true: Array, y_pred: Array) -> float:
        residuals = y_true - y_pred
        return cls._compute_share_explained(y_true=y_true, errors=residuals - residuals.mean())

    @classmethod
    def _compute_share_explained(cls, y_true: Array, errors: Array) -> float:
        if SpreadCalculator.is_constant(values=y_true):
            return np.nan
        ratio = cls._compute_root_mean_square(values=errors) / cls._compute_root_mean_square(
            values=y_true - y_true.mean()
        )
        return 1 - ratio * ratio

    @staticmethod
    def _compute_root_mean_square(values: Array) -> float:
        largest = float(np.abs(values).max())
        if largest == 0:
            return 0.0
        # Scaled, as the squares of tiny and of huge numbers leave the range of a float.
        return largest * float(np.sqrt(np.mean(a=(values / largest) ** 2)))

    @staticmethod
    def _compute_mape(y_true: Array, y_pred: Array) -> float:
        if (y_true == 0).any():
            return np.nan
        # scikit-learn divides by 2.2e-16 if a true value is smaller than that.
        return float(np.mean(np.abs((y_true - y_pred) / y_true)))

    @classmethod
    def _compute_spearman_correlation(cls, y_true: Array, y_pred: Array) -> float:
        # The Spearman correlation is the Pearson correlation of the ranks.
        return cls._compute_pearson_correlation(
            y_true=rankdata(a=y_true), y_pred=rankdata(a=y_pred)
        )

    @classmethod
    def _compute_pearson_correlation(cls, y_true: Array, y_pred: Array) -> float:
        if SpreadCalculator.is_constant(values=y_true) or SpreadCalculator.is_constant(
            values=y_pred
        ):
            return np.nan
        return float(pearsonr(x=y_true, y=y_pred).statistic)
