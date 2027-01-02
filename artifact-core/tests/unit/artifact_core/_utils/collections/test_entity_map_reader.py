import re
from collections.abc import Hashable, Mapping
from typing import Any

import pandas as pd
import pytest
from artifact_core._utils.collections.entity_map_reader import EntityMapReader


@pytest.mark.parametrize("mapping", [{"a": 1, "b": 2}, pd.Series({"a": 1, "b": 2})])
def test_read(mapping: Mapping[Hashable, int]) -> None:
    assert EntityMapReader.read(mapping=mapping) == {"a": 1, "b": 2}


def test_read_raises_on_repeated_identifiers() -> None:
    # A Series is not a Mapping to the type checker.
    mapping: Any = pd.Series(data=[1, 2, 3], index=["a", "b", "a"])
    expected_message = "1 identifier(s) appear more than once: ['a']"
    with pytest.raises(ValueError, match=f"^{re.escape(expected_message)}$"):
        EntityMapReader.read(mapping=mapping)


@pytest.mark.parametrize("mapping", [[1.0, 2.0], "ab", 3])
def test_read_raises_on_other_types(mapping: Any) -> None:  # a wrong type on purpose
    with pytest.raises(TypeError, match=f"for example a dict, got {type(mapping).__name__}"):
        EntityMapReader.read(mapping=mapping)
