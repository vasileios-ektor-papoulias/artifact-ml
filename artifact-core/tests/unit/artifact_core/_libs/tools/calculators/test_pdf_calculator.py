import numpy as np
import pandas as pd
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.pdf_calculator import PDFCalculator
from scipy.stats import gaussian_kde

_kde_a = gaussian_kde(dataset=np.array([0.0, 0.0, 1.0, 4.0]))
_kde_b = gaussian_kde(dataset=np.array([1.0, 3.0]))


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
        (
            [[2.0, 2.0 + 1e-15]],
            np.array([[0.0, 1.5, 2.0, 0.0, np.nan], [0.0, 2.0, 2.5, 2.0, np.nan]]),
        ),
        ([[2.0]], np.array([[0.0, 1.5, 2.0, 0.0, np.nan], [0.0, 2.0, 2.5, 2.0, np.nan]])),
        ([[np.nan]], np.empty(shape=(0, 5))),
        ([[np.inf, -np.inf]], np.empty(shape=(0, 5))),
        ([[]], np.empty(shape=(0, 5))),
        ([], np.empty(shape=(0, 5))),
    ],
)
def test_compute(samples: list[list[float]], expected: Array) -> None:
    seq_samples = [pd.Series(data=sample, dtype=float) for sample in samples]
    result = PDFCalculator.compute(seq_samples=seq_samples, n_bins=2)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("sample", [[0.0, 0.0, 1.0, 4.0], [0.0, 0.0, 1.0, 4.0, np.nan, np.inf]])
def test_compute_bins(sample: list[float]) -> None:
    result = PDFCalculator.compute_bins(seq_samples=[pd.Series(sample)], n_bins=2)
    np.testing.assert_allclose(result, [[0, 0, 2, 3 / 8], [0, 2, 4, 1 / 8]])


@pytest.mark.parametrize("sample", [[0.0, 0.0, 1.0, 4.0], [0.0, 0.0, 1.0, 4.0, np.nan, np.inf]])
def test_compute_curves(sample: list[float]) -> None:
    result = PDFCalculator.compute_curves(seq_samples=[pd.Series(sample)])
    points = np.linspace(start=0, stop=4, num=200)
    np.testing.assert_array_equal(result[:, 0], np.zeros(200))
    np.testing.assert_allclose(result[:, 1], points)
    np.testing.assert_allclose(result[:, 2], _kde_a.evaluate(points=points))


@pytest.mark.parametrize(
    "sample, expected_n_rows",
    [([2.0, 2.0], 200), ([1.0 - 1e-15, 1.0], 200), ([], 0), ([np.inf], 0)],
)
def test_compute_curves_without_spread(sample: list[float], expected_n_rows: int) -> None:
    result = PDFCalculator.compute_curves(seq_samples=[pd.Series(sample, dtype=float)])
    assert result.shape == (expected_n_rows, 3)
    assert np.isnan(result[:, 2]).all()


@pytest.mark.parametrize("scale", [1e-200, 1e160, 1e300])
def test_compute_with_extreme_values(scale: float) -> None:
    sample = np.array([0.0, 0.0, 1.0, 4.0])
    arr_bins = PDFCalculator.compute(seq_samples=[pd.Series(sample * scale)], n_bins=2)
    density = _kde_a.evaluate(points=[1.0, 3.0])
    np.testing.assert_allclose(arr_bins[:, 3] * scale, [3 / 8, 1 / 8])
    np.testing.assert_allclose(arr_bins[:, 4] * scale, density)
    arr_curves = PDFCalculator.compute_curves(seq_samples=[pd.Series(sample * scale)])
    points = np.linspace(start=0, stop=4, num=200)
    np.testing.assert_allclose(arr_curves[:, 2] * scale, _kde_a.evaluate(points=points))


@pytest.mark.parametrize("value", [5e15, -1e20, 1e300])
def test_compute_bins_of_large_equal_values(value: float) -> None:
    arr_bins = PDFCalculator.compute_bins(seq_samples=[pd.Series([value, value])], n_bins=50)
    _, left, right, density = arr_bins.T
    assert (left < right).all()
    assert left[0] < value < right[-1]
    assert np.sum((right - left) * density) == pytest.approx(1)


def test_compute_with_magnitude() -> None:
    sample = pd.Series([0.0, 1e-8, 3e-8])
    arr_bins = PDFCalculator.compute(seq_samples=[sample], n_bins=2, magnitude=1e8)
    np.testing.assert_allclose(arr_bins[:, 1:4], [[-0.5, 0, 0], [0, 0.5, 2]])
    assert np.isnan(arr_bins[:, 4]).all()
    arr_curves = PDFCalculator.compute_curves(seq_samples=[sample], magnitude=1e8)
    assert np.isnan(arr_curves[:, 2]).all()
