import pytest
from artifact_experiment._base.components.resources.cache import CacheCallbackResources

from tests._support.components.callbacks import CountingCacheCallback, FailingCacheCallback


@pytest.mark.parametrize(
    "trigger, expected_key", [(None, "LOSS"), ("EPOCH", "LOSS_EPOCH"), ("", "LOSS_")]
)
def test_execute_valid(trigger: str | None, expected_key: str) -> None:
    callback = CountingCacheCallback(base_key="LOSS")
    assert callback.cache == {"LOSS": None}
    for expected_value in (1.0, 2.0):
        callback.execute(resources=CacheCallbackResources(trigger=trigger))
        assert callback.base_key == "LOSS"
        assert callback.key == expected_key
        assert callback.value == expected_value
        assert callback.cache == {expected_key: expected_value}


def test_execute_raises() -> None:
    callback = FailingCacheCallback(base_key="LOSS")
    with pytest.raises(ArithmeticError):
        callback.execute(resources=CacheCallbackResources(trigger="EPOCH"))
    assert callback.cache == {"LOSS_EPOCH": None}


def test_clear_valid() -> None:
    callback = CountingCacheCallback(base_key="LOSS")
    callback.execute(resources=CacheCallbackResources(trigger="EPOCH"))
    callback.clear()
    assert callback.key == "LOSS"
    assert callback.value is None
    assert callback.cache == {"LOSS": None}


def test_cache_valid_is_a_copy() -> None:
    callback = CountingCacheCallback(base_key="LOSS")
    cache = callback.cache
    callback.execute(resources=CacheCallbackResources())
    assert cache == {"LOSS": None}
