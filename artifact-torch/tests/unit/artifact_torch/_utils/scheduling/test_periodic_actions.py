import pytest
from artifact_torch._utils.scheduling.periodic_actions import PeriodicActionTrigger


@pytest.mark.parametrize(
    "step, period, expected",
    [(0, 1, True), (1, 1, True), (1, 2, False), (4, 2, True), (1, 0, False), (1, -1, False)],
)
def test_should_trigger_valid(step: int, period: int, expected: bool) -> None:
    assert PeriodicActionTrigger.should_trigger(step=step, period=period) is expected
