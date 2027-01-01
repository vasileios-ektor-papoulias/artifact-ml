import pytest
from artifact_torch._base.components.resources.periodic import (
    PeriodicCacheCallbackResources,
    PeriodicCallbackResources,
    PeriodicTrackingCallbackResources,
)

from tests._support.periodic import RecordingCallback, StepCacheCallback, StepTrackingCallback

PERIOD_PARAMS = pytest.mark.parametrize(
    "period, expected_steps", [(1, [1, 2, 3, 4]), (2, [2, 4]), (5, []), (0, []), (-1, [])]
)


@PERIOD_PARAMS
def test_periodic_callback_execute_valid(period: int, expected_steps: list[int]) -> None:
    callback = RecordingCallback(period=period)
    assert callback.execution_interval == period
    for step in range(1, 5):
        callback.execute(resources=PeriodicCallbackResources(step=step))
    assert callback.steps == expected_steps


@PERIOD_PARAMS
def test_periodic_cache_callback_execute_valid(period: int, expected_steps: list[int]) -> None:
    callback = StepCacheCallback(base_key="STEP", period=period)
    assert callback.execution_interval == period
    for step in range(1, 5):
        callback.execute(resources=PeriodicCacheCallbackResources(step=step))
        assert callback.cache == ({"STEP": float(step)} if step in expected_steps else {})


@PERIOD_PARAMS
def test_periodic_tracking_callback_execute_valid(period: int, expected_steps: list[int]) -> None:
    callback = StepTrackingCallback(base_key="STEP", period=period)
    assert callback.execution_interval == period
    for step in range(1, 5):
        callback.execute(resources=PeriodicTrackingCallbackResources(step=step))
        assert callback.cache == ({"STEP": float(step)} if step in expected_steps else {})
