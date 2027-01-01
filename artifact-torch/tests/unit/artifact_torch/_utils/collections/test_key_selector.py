from artifact_torch._utils.collections.key_selector import KeySelector


def test_get_non_null_keys_valid() -> None:
    assert KeySelector.get_non_null_keys(d={"a": 1, "b": None, "c": 0}) == {"a", "c"}


def test_get_common_non_null_keys_valid() -> None:
    common = KeySelector.get_common_non_null_keys(
        {"a": 1, "b": None, "c": 0}, {"a": 2, "b": 3, "c": 0, "d": 4}
    )
    assert common == {"a", "c"}


def test_get_common_keys_valid() -> None:
    assert KeySelector.get_common_keys({"a": 1, "b": None}, {"b": 2, "c": 3}) == {"b"}


def test_get_common_keys_valid_without_mappings() -> None:
    assert KeySelector.get_common_keys() == set()
    assert KeySelector.get_common_non_null_keys() == set()


def test_restrict_to_keys_valid() -> None:
    restricted = KeySelector.restrict_to_keys(d={"a": 1, "b": 2}, keys_from={"b": None, "c": None})
    assert restricted == {"b": 2}
