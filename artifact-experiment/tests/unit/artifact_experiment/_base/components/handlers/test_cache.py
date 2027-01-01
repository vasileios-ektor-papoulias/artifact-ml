import pytest
from artifact_experiment._base.components.handlers.cache import CacheCallbackHandler
from artifact_experiment._base.components.resources.cache import CacheCallbackResources

from tests._support.components.callbacks import CountingCacheCallback, FailingCacheCallback


def test_execute_valid() -> None:
    handler = CacheCallbackHandler(
        callbacks=[CountingCacheCallback(base_key="LOSS"), CountingCacheCallback(base_key="ERROR")]
    )
    assert handler.cache == {"LOSS": None, "ERROR": None}
    assert handler.active_cache == {}
    handler.execute(resources=CacheCallbackResources(trigger="FIRST"))
    assert handler.cache == {"LOSS_FIRST": 1.0, "ERROR_FIRST": 1.0}
    handler.execute(resources=CacheCallbackResources(trigger="SECOND"))
    assert handler.cache == {"LOSS_SECOND": 2.0, "ERROR_SECOND": 2.0}
    assert handler.active_cache == handler.cache


def test_execute_raises() -> None:
    callbacks = [CountingCacheCallback(base_key="LOSS"), FailingCacheCallback(base_key="ERROR")]
    handler = CacheCallbackHandler(callbacks=callbacks)
    with pytest.raises(ArithmeticError):
        handler.execute(resources=CacheCallbackResources())
    assert handler.active_cache == {}
    handler.update_cache()
    assert handler.active_cache == {"LOSS": 1.0}


def test_clear_valid() -> None:
    callback = CountingCacheCallback(base_key="LOSS")
    handler = CacheCallbackHandler(callbacks=[callback])
    handler.execute(resources=CacheCallbackResources(trigger="FIRST"))
    handler.clear()
    assert handler.cache == {"LOSS": None}
    assert callback.value is None


def test_cache_valid_without_callbacks() -> None:
    handler = CacheCallbackHandler()
    handler.execute(resources=CacheCallbackResources())
    assert handler.cache == {}
