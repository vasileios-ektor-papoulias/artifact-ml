import pytest
from artifact_torch._base.components.early_stopping.stopper import StopperUpdateData
from artifact_torch._impl.early_stopping.epoch_bound import EpochBoundStopper


@pytest.mark.parametrize(
    "n_epochs_elapsed, expected", [(0, False), (2, False), (3, True), (4, True)]
)
def test_stopping_condition_met_valid(n_epochs_elapsed: int, expected: bool) -> None:
    stopper = EpochBoundStopper(max_n_epochs=3)
    stopper.update(update_data=StopperUpdateData(n_epochs_elapsed=n_epochs_elapsed))
    assert stopper.stopping_condition_met() is expected
