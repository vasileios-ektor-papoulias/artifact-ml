import pytest
from artifact_experiment._utils.filesystem.safe_names import SafeNameFormatter


@pytest.mark.parametrize(
    "names, expected",
    [
        ([], []),
        (["a", "v1.0", "two words", "Ä$"], ["a", "v1.0", "two words", "Ä$"]),
        (["n/a", "n\\b", "a: x", "b?\n", ""], ["n_a", "n_b", "a_ x", "b__", "_"]),
        (["../x"], [".._x"]),
        (["x" * 300], ["x" * 100]),
        (["x" * 300, "x" * 200], ["x" * 100, "x" * 100 + "_2"]),
        (["Cat", "cat", "CAT"], ["Cat", "cat_2", "CAT_3"]),
        (["a/b", "a_b"], ["a_b_2", "a_b"]),
        (["a/b", "a_b", "a_b_2"], ["a_b_3", "a_b", "a_b_2"]),
    ],
)
def test_format_all(names: list[str], expected: list[str]) -> None:
    name_to_safe = SafeNameFormatter.format_all(names=names)
    assert [name_to_safe[name] for name in names] == expected


def test_format_all_with_forbidden_characters() -> None:
    name_to_safe = SafeNameFormatter.format_all(names=["R&D", "a/b"], forbidden_characters="[&]")
    assert name_to_safe == {"R&D": "R_D", "a/b": "a/b"}
