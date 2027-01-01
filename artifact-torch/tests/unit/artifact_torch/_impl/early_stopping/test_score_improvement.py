import pytest
from artifact_torch._base.components.early_stopping.patience import PatienceStopperUpdateData
from artifact_torch._base.components.early_stopping.single_score import SingleScoreStopper
from artifact_torch._impl.early_stopping.score_improvement import (
    ScoreMaximizationStopper,
    ScoreMinimizationStopper,
)


def update(stopper: SingleScoreStopper, scores: list[float]) -> None:
    for epoch, score in enumerate(scores, start=1):
        stopper.update(
            update_data=PatienceStopperUpdateData(n_epochs_elapsed=epoch, criterion=score)
        )


@pytest.mark.parametrize(
    "scores, expected",
    [
        ([], False),
        ([1.0, 2.0], False),
        ([1.0, 2.0, 3.0], True),
        ([1.0, 1.0, 1.0], True),
        ([1.0, 2.0, 0.5], False),
        ([1.0, 0.5, 2.0], False),
        ([1.0, 0.5, 2.0, 3.0], True),
    ],
)
def test_stopping_condition_met_valid_when_minimizing(scores: list[float], expected: bool) -> None:
    stopper = ScoreMinimizationStopper(patience=2)
    update(stopper=stopper, scores=scores)
    assert stopper.stopping_condition_met() is expected


@pytest.mark.parametrize(
    "scores, expected",
    [
        ([], False),
        ([3.0, 2.0], False),
        ([3.0, 2.0, 1.0], True),
        ([1.0, 1.0, 1.0], True),
        ([3.0, 2.0, 3.5], False),
        ([1.0, 3.0, 2.0, 1.0], True),
    ],
)
def test_stopping_condition_met_valid_when_maximizing(scores: list[float], expected: bool) -> None:
    stopper = ScoreMaximizationStopper(patience=2)
    update(stopper=stopper, scores=scores)
    assert stopper.stopping_condition_met() is expected


@pytest.mark.parametrize("stopper_class", [ScoreMinimizationStopper, ScoreMaximizationStopper])
def test_stopping_condition_met_valid_at_epoch_bound(
    stopper_class: type[SingleScoreStopper],
) -> None:
    stopper = stopper_class(patience=5, max_n_epochs=2)
    update(stopper=stopper, scores=[1.0])
    assert not stopper.stopped
    update(stopper=stopper, scores=[1.0, 2.0])
    assert stopper.stopped
