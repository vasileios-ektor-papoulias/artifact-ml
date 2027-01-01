import pytest
from artifact_torch._base.components.cache.cache import (
    AlignedCache,
    Cache,
    CacheMode,
    StandardCache,
)


def test_append_valid_in_standard_mode() -> None:
    cache = StandardCache[int]()
    cache.append(items={"a": 1})
    cache.append(items={"a": 2, "b": 3})
    assert cache.keys == ["a", "b"]
    assert cache["a"] == [1, 2]
    assert cache["b"] == [3]
    assert cache.n_entries == 2


def test_append_valid_in_aligned_mode() -> None:
    cache = AlignedCache[int]()
    cache.append(items={"a": 1})
    cache.append(items={"b": 2})
    cache.append(items={"a": 3, "b": 4})
    assert cache["a"] == [1, None, 3]
    assert cache["b"] == [None, 2, 4]
    assert cache.n_entries == 3


def test_append_raises() -> None:
    cache = Cache[int](mode="UNKNOWN")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid cache mode: UNKNOWN"):
        cache.append(items={"a": 1})


def test_get_full_history_valid() -> None:
    cache = Cache[int]()
    cache.append(items={"a": 1})
    cache.append(items={"a": 2})
    assert cache.get_full_history(key="a") == [1, 2]


def test_get_full_history_valid_with_unknown_key() -> None:
    cache = Cache[int]()
    assert cache.get_full_history(key="a") is None
    assert cache.keys == []


@pytest.mark.parametrize("mode", list(CacheMode))
def test_clear_valid(mode: CacheMode) -> None:
    cache = Cache[int](mode=mode)
    assert cache.is_empty
    cache.append(items={"a": 1})
    assert not cache.is_empty
    cache.clear()
    assert cache.is_empty
    assert cache.keys == []


@pytest.mark.parametrize(
    "key, default, expected", [("a", None, 2), ("a", 9, 2), ("b", None, None), ("b", 9, 9)]
)
def test_get_latest_valid(key: str, default: int | None, expected: int | None) -> None:
    cache = StandardCache[int]()
    cache.append(items={"a": 1})
    cache.append(items={"a": 2})
    assert cache.get_latest(key=key, default=default) == expected


def test_getitem_valid_with_missing_key() -> None:
    assert StandardCache[int]()["a"] is None


def test_repr_valid() -> None:
    cache = StandardCache[int]()
    cache.append(items={"a": 1, "b": 2})
    assert repr(cache) == "Cache(['a', 'b'])"


def test_append_valid_in_aligned_mode_without_items() -> None:
    cache = AlignedCache[int]()
    cache.append(items={})
    cache.append(items={})
    cache.append(items={"a": 1})
    assert cache["a"] == [None, None, 1]
    assert cache.n_entries == 3
