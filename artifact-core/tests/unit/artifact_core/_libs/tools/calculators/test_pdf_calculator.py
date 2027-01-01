import numpy as np
import pandas as pd
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.pdf_calculator import PDFCalculator
from scipy.stats import gaussian_kde

_kde_a = gaussian_kde(dataset=[0.0, 0.0, 1.0, 4.0])
_kde_b = gaussian_kde(dataset=[1.0, 3.0])


@pytest.mark.parametrize(
    "samples, expected",
    [
        (
            [[0.0, 0.0, 1.0, 4.0], [1.0, np.nan, 3.0]],
            np.array(
                [
                    [0.0, 0.0, 2.0, 3 / 8, _kde_a.evaluate(points=1.0).item()],
                    [0.0, 2.0, 4.0, 1 / 8, _kde_a.evaluate(points=3.0).item()],
                    [1.0, 1.0, 2.0, 1 / 2, _kde_b.evaluate(points=1.5).item()],
                    [1.0, 2.0, 3.0, 1 / 2, _kde_b.evaluate(points=2.5).item()],
                ]
            ),
        ),
        ([[2.0, 2.0]], np.array([[0.0, 1.5, 2.0, 0.0, np.nan], [0.0, 2.0, 2.5, 2.0, np.nan]])),
        ([[2.0]], np.array([[0.0, 1.5, 2.0, 0.0, np.nan], [0.0, 2.0, 2.5, 2.0, np.nan]])),
        ([[np.nan]], np.empty(shape=(0, 5))),
        ([[]], np.empty(shape=(0, 5))),
        ([], np.empty(shape=(0, 5))),
    ],
)
def test_compute(samples: list[list[float]], expected: Array) -> None:
    seq_samples = [pd.Series(data=sample, dtype=float) for sample in samples]
    result = PDFCalculator.compute(seq_samples=seq_samples, n_bins=2)
    np.testing.assert_allclose(result, expected)
