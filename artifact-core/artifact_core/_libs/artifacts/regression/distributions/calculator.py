from collections.abc import Hashable, Mapping, Sequence

import pandas as pd

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.regression.residuals.calculator import ResidualCalculator
from artifact_core._libs.tools.calculators.cdf_calculator import CDFCalculator
from artifact_core._libs.tools.calculators.pdf_calculator import PDFCalculator


class RegressionDistributionCalculator:
    _n_bins = 50

    @classmethod
    def compute_residual_pdf(
        cls, true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
    ) -> Array:
        sr_residuals = cls._get_residuals(true=true, predicted=predicted)
        return PDFCalculator.compute(
            seq_samples=[sr_residuals],
            n_bins=cls._n_bins,
            magnitude=cls._get_magnitude(true=true, predicted=predicted),
        )

    @classmethod
    def compute_residual_curve(
        cls, true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
    ) -> Array:
        sr_residuals = cls._get_residuals(true=true, predicted=predicted)
        return PDFCalculator.compute_curves(
            seq_samples=[sr_residuals],
            magnitude=cls._get_magnitude(true=true, predicted=predicted),
        )

    @classmethod
    def compute_target_pdf(
        cls, true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
    ) -> Array:
        seq_samples = cls._get_targets(true=true, predicted=predicted)
        return PDFCalculator.compute(seq_samples=seq_samples, n_bins=cls._n_bins)

    @classmethod
    def compute_target_curves(
        cls, true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
    ) -> Array:
        seq_samples = cls._get_targets(true=true, predicted=predicted)
        return PDFCalculator.compute_curves(seq_samples=seq_samples)

    @staticmethod
    def compute_absolute_error_cdf(
        true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
    ) -> Array:
        absolute_errors = ResidualCalculator.compute_absolute_errors(true=true, predicted=predicted)
        return CDFCalculator.compute(seq_samples=[pd.Series(data=absolute_errors)])

    @staticmethod
    def _get_residuals(
        true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
    ) -> pd.Series:
        return pd.Series(data=ResidualCalculator.compute_residuals(true=true, predicted=predicted))

    @staticmethod
    def _get_magnitude(
        true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
    ) -> float:
        return max(abs(value) for value in [*true.values(), *predicted.values()])

    @staticmethod
    def _get_targets(
        true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
    ) -> Sequence[pd.Series]:
        return [pd.Series(data=list(values.values()), dtype=float) for values in (true, predicted)]
