import numpy as np
import pandas as pd
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.cdf_calculator import CDFCalculator


@pytest.mark.parametrize(
    "samples, expected",
    [
        (
            [[3.0, 1.0], [5.0, 5.0, 2.0, 7.0]],
            np.array(
                [
                    [0.0, 1.0, 0.5],
                    [0.0, 3.0, 1.0],
                    [1.0, 2.0, 0.25],
                    [1.0, 5.0, 0.5],
                    [1.0, 5.0, 0.75],
                    [1.0, 7.0, 1.0],
                ]
            ),
        ),
        ([[3.0, np.nan, 1.0, np.nan]], np.array([[0.0, 1.0, 0.25], [0.0, 3.0, 0.5]])),
        ([[]], np.empty(shape=(0, 3))),
    ],
)
def test_compute(samples: list[list[float]], expected: Array) -> None:
    result = CDFCalculator.compute(
        seq_samples=[pd.Series(sample, dtype=float) for sample in samples]
    )
    np.testing.assert_allclose(result, expected)
