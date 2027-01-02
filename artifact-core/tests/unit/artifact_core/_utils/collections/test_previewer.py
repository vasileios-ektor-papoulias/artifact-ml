import pytest
from artifact_core._utils.collections.previewer import Previewer


@pytest.mark.parametrize(
    "items, expected",
    [
        ([], "[]"),
        (["a", 1], "['a', 1]"),
        (range(5), "[0, 1, 2, 3, 4]"),
        (range(6), "[0, 1, 2, 3, 4]..."),
    ],
)
def test_preview(items: list[object] | range, expected: str) -> None:
    assert Previewer.preview(items=items) == expected
