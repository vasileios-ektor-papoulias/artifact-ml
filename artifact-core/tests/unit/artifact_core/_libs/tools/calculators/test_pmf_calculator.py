import numpy as np
import pandas as pd
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.pmf_calculator import PMFCalculator


@pytest.mark.parametrize(
    "samples, unique_categories, expected",
    [
        (
            [["b", "a", "b", "b"], ["c", "b"]],
            ["a", "b", "c"],
            np.array(
                [
                    [0.0, 0.0, 0.25],
                    [0.0, 1.0, 0.75],
                    [0.0, 2.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.5],
                    [1.0, 2.0, 0.5],
                ]
            ),
        ),
        ([[]], ["a", "b"], np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])),
        ([["a"]], [], np.empty(shape=(0, 3))),
    ],
)
def test_compute(samples: list[list[str]], unique_categories: list[str], expected: Array) -> None:
    result = PMFCalculator.compute(
        seq_samples=[pd.Series(sample, dtype=object) for sample in samples],
        unique_categories=unique_categories,
    )
    np.testing.assert_allclose(result, expected)
