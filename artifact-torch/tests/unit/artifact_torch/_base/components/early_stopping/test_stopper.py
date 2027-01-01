from artifact_torch._base.components.early_stopping.stopper import StopperUpdateData
from artifact_torch._impl.early_stopping.epoch_bound import EpochBoundStopper


def test_update_valid() -> None:
    stopper = EpochBoundStopper(max_n_epochs=2)
    assert stopper.max_n_epochs == 2
    assert not stopper.stopped
    assert stopper.n_epochs_elapsed == 0
    stopper.update(update_data=StopperUpdateData(n_epochs_elapsed=1))
    assert not stopper.stopped
    assert stopper.n_epochs_elapsed == 1
    stopper.update(update_data=StopperUpdateData(n_epochs_elapsed=2))
    assert stopper.stopped
    assert stopper.n_epochs_elapsed == 2
