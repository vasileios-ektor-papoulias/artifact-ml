from artifact_torch._base.components.early_stopping.patience import PatienceStopperUpdateData
from artifact_torch._impl.early_stopping.score_improvement import ScoreMinimizationStopper


def test_scores_valid_before_first_update() -> None:
    stopper = ScoreMinimizationStopper(patience=2)
    assert stopper.score_history == []
    assert stopper.latest_score is None
    assert stopper.earliest_score is None
    assert stopper.min_score is None
    assert stopper.max_score is None


def test_scores_valid_after_updates() -> None:
    stopper = ScoreMinimizationStopper(patience=3)
    for epoch, criterion in enumerate([2.0, 0.0, 5.0, 1.0], start=1):
        stopper.update(
            update_data=PatienceStopperUpdateData(n_epochs_elapsed=epoch, criterion=criterion)
        )
    assert stopper.score_history == [2.0, 0.0, 5.0, 1.0]
    assert stopper.latest_score == 1.0
    assert stopper.earliest_score == 2.0
    assert stopper.min_score == 0.0
    assert stopper.max_score == 5.0
