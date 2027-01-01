import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.array_stacker import ArrayStacker


@pytest.mark.parametrize(
    "number_to_array, expected",
    [
        (
            {0: np.array([[1.0, 2.0], [3.0, 4.0]]), 2: np.array([[5.0, 6.0]])},
            np.array([[0.0, 1.0, 2.0], [0.0, 3.0, 4.0], [2.0, 5.0, 6.0]]),
        ),
        (
            {0: np.empty(shape=(0, 2)), 1: np.array([[5.0, 6.0]])},
            np.array([[1.0, 5.0, 6.0]]),
        ),
        ({}, np.empty(shape=(0, 3))),
    ],
)
def test_stack(number_to_array: dict[int, Array], expected: Array) -> None:
    result = ArrayStacker.stack(number_to_array=number_to_array, n_columns=2)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "number, expected",
    [
        (0, np.array([[1.0, 2.0], [3.0, 4.0]])),
        (2, np.array([[5.0, 6.0]])),
        (1, np.empty(shape=(0, 2))),
    ],
)
def test_select(number: int, expected: Array) -> None:
    arr_stacked = np.array([[0.0, 1.0, 2.0], [0.0, 3.0, 4.0], [2.0, 5.0, 6.0]])
    result = ArrayStacker.select(arr_stacked=arr_stacked, number=number)
    np.testing.assert_array_equal(result, expected)
