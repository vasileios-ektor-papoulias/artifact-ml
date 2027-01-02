import re
from enum import Enum

import pytest
from artifact_core._utils.enums.enum_resolver import EnumResolver


class Color(Enum):
    RED = "r"
    BLUE = "b"


@pytest.mark.parametrize("value", [Color.BLUE, "BLUE"])
def test_resolve(value: Color | str) -> None:
    assert EnumResolver.resolve(value=value, enum_class=Color) is Color.BLUE


@pytest.mark.parametrize("value", ["GREEN", "b", "blue", 1, None, ["RED"]])
def test_resolve_raises(value: object) -> None:
    expected_message = f"Unknown Color: {value!r}. Known names: RED, BLUE."
    with pytest.raises(ValueError, match=f"^{re.escape(expected_message)}$"):
        EnumResolver.resolve(value=value, enum_class=Color)  # type: ignore[arg-type]
