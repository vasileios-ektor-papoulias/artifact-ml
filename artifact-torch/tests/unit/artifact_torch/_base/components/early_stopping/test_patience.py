from artifact_torch._base.components.early_stopping.patience import PatienceStopperUpdateData
from artifact_torch._impl.early_stopping.score_improvement import ScoreMinimizationStopper


def test_update_valid() -> None:
    stopper = ScoreMinimizationStopper(patience=2)
    assert stopper.patience == 2
    assert stopper.criterion_history == []
    assert stopper.latest_criterion is None
    assert stopper.earliest_criterion is None
    for epoch, criterion in enumerate([4.0, 3.0, 2.0, 1.0], start=1):
        stopper.update(
            update_data=PatienceStopperUpdateData(n_epochs_elapsed=epoch, criterion=criterion)
        )
    assert stopper.n_epochs_elapsed == 4
    assert stopper.criterion_history == [3.0, 2.0, 1.0]
    assert stopper.latest_criterion == 1.0
    assert stopper.earliest_criterion == 3.0
