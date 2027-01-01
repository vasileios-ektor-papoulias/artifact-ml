import numpy as np
import pandas as pd
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.table_comparison.cdf.calculator import TabularCDFCalculator


@pytest.fixture
def seq_datasets() -> list[pd.DataFrame]:
    return [
        pd.DataFrame({"cat": ["a", "b"], "x": [2.0, 1.0], "y": [5.0, 5.0]}),
        pd.DataFrame({"cat": ["a"], "x": [3.0], "y": [6.0]}),
    ]


def test_compute_collection(seq_datasets: list[pd.DataFrame]) -> None:
    result = TabularCDFCalculator.compute_collection(
        seq_datasets=seq_datasets, cts_features=["x", "y"]
    )
    assert list(result) == ["x", "y"]
    np.testing.assert_allclose(result["x"], np.array([[0, 1, 0.5], [0, 2, 1], [1, 3, 1]]))
    np.testing.assert_allclose(result["y"], np.array([[0, 5, 0.5], [0, 5, 1], [1, 6, 1]]))


@pytest.mark.parametrize(
    "cts_features, expected",
    [
        (
            ["x", "y"],
            np.array(
                [
                    [1, 0, 1, 0.5],
                    [1, 0, 2, 1],
                    [1, 1, 3, 1],
                    [2, 0, 5, 0.5],
                    [2, 0, 5, 1],
                    [2, 1, 6, 1],
                ]
            ),
        ),
        ([], np.empty(shape=(0, 4))),
    ],
)
def test_compute_combined(
    seq_datasets: list[pd.DataFrame], cts_features: list[str], expected: Array
) -> None:
    result = TabularCDFCalculator.compute_combined(
        seq_datasets=seq_datasets, features_order=["cat", "x", "y"], cts_features=cts_features
    )
    np.testing.assert_allclose(result, expected)
