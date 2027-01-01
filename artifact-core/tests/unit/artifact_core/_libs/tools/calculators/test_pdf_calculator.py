import numpy as np
import pandas as pd
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.pdf_calculator import PDFCalculator
from scipy.stats import gaussian_kde


def test_compute() -> None:
    sr_real = pd.Series([0.0, 0.0, 1.0, 4.0])
    sr_synthetic = pd.Series([1.0, np.nan, 3.0])
    result = PDFCalculator.compute(ls_samples=[sr_real, sr_synthetic], n_bins=2)
    np.testing.assert_allclose(
        result[:, :4],
        [[0, 0, 2, 3 / 8], [0, 2, 4, 1 / 8], [1, 1, 2, 1 / 2], [1, 2, 3, 1 / 2]],
    )
    np.testing.assert_allclose(result[:2, 4], gaussian_kde(dataset=sr_real)([1.0, 3.0]))
    np.testing.assert_allclose(result[2:, 4], gaussian_kde(dataset=[1.0, 3.0])([1.5, 2.5]))


@pytest.mark.parametrize(
    "data, expected",
    [
        ([2.0, 2.0], np.array([[0.0, 1.5, 2.0, 0.0, np.nan], [0.0, 2.0, 2.5, 2.0, np.nan]])),
        ([2.0], np.array([[0.0, 1.5, 2.0, 0.0, np.nan], [0.0, 2.0, 2.5, 2.0, np.nan]])),
        ([np.nan], np.empty(shape=(0, 5))),
        ([], np.empty(shape=(0, 5))),
    ],
)
def test_compute_without_smoothed_density(data: list[float], expected: Array) -> None:
    result = PDFCalculator.compute(ls_samples=[pd.Series(data, dtype=float)], n_bins=2)
    np.testing.assert_allclose(result, expected)
