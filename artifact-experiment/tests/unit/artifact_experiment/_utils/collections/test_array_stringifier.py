import numpy as np
import pytest
from artifact_core.typing import Array
from artifact_experiment._utils.collections.array_stringifier import ArrayStringifer


@pytest.mark.parametrize(
    "array, expected",
    [
        (np.array([1, 2]), "[1, 2]"),
        (np.array([[0.5, 1.0], [1.5, 2.0]]), "[[0.5, 1.0], [1.5, 2.0]]"),
        (np.array([]), "[]"),
        (np.array(3.0), "3.0"),
        (np.array([np.nan, np.inf]), "[NaN, Infinity]"),
    ],
)
def test_stringify_valid(array: Array, expected: str) -> None:
    assert ArrayStringifer.stringify(array=array) == expected
