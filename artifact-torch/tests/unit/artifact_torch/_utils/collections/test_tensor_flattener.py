from typing import Any

import pytest
import torch
from artifact_torch._utils.collections.tensor_flattener import TensorFlattener

T_ONE = torch.ones(1)
T_TWO = torch.ones(2)


@pytest.mark.parametrize(
    "x, expected_sizes",
    [
        (T_ONE, [1]),
        ([T_TWO, T_ONE], [2, 1]),
        ((T_TWO, [T_ONE, T_TWO]), [2, 1, 2]),
        ({"a": T_ONE, "b": {"c": (T_TWO,)}}, [1, 2]),
        ({"a": "text", "b": None, "c": T_ONE}, [1]),
        (None, []),
    ],
)
def test_flatten_tensors_valid(x: Any, expected_sizes: list[int]) -> None:
    assert [t.numel() for t in TensorFlattener.flatten_tensors(x=x)] == expected_sizes
