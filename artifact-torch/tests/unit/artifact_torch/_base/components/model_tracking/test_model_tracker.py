from dataclasses import dataclass

from artifact_torch._base.components.model_tracking.model_tracker import (
    ModelTracker,
    ModelTrackingCriterion,
)
from artifact_torch._base.components.model_tracking.single_score import SingleScoreCriterion
from torch import nn

from tests._support.models import LinearModel
from tests._support.trainers import LowestScoreTracker


@dataclass
class EpochCriterion(ModelTrackingCriterion):
    epoch: int


class LatestEpochTracker(ModelTracker[EpochCriterion]):
    @classmethod
    def _new_criterion_is_best(
        cls, new_criterion: EpochCriterion, best_criterion: EpochCriterion
    ) -> bool:
        return new_criterion.epoch > best_criterion.epoch

    @classmethod
    def _get_initial_best_criterion(cls) -> EpochCriterion:
        return EpochCriterion(epoch=0)


def test_best_criterion_valid_before_first_update() -> None:
    assert LatestEpochTracker().best_criterion == EpochCriterion(epoch=0)


def test_update_valid() -> None:
    tracker = LowestScoreTracker()
    assert tracker.best_model_state == {}
    assert tracker.best_epoch == 0
    tracker.update(
        model=LinearModel(weight=1.0), criterion=SingleScoreCriterion(score=0.5), epoch=1
    )
    assert tracker.best_model_state["linear.weight"].item() == 1.0
    assert tracker.best_epoch == 1


def test_update_valid_when_criterion_is_not_best() -> None:
    tracker = LowestScoreTracker()
    tracker.update(model=LinearModel(), criterion=SingleScoreCriterion(score=float("inf")), epoch=1)
    assert tracker.best_model_state == {}
    assert tracker.best_epoch == 0


def test_reset_valid() -> None:
    tracker = LowestScoreTracker()
    tracker.update(model=LinearModel(), criterion=SingleScoreCriterion(score=0.5), epoch=1)
    tracker.reset()
    assert tracker.best_model_state == {}
    assert tracker.best_epoch == 0
    assert tracker.best_criterion == SingleScoreCriterion(score=float("inf"))


def test_update_valid_after_best_epoch() -> None:
    tracker = LowestScoreTracker()
    for epoch, score in enumerate([0.5, 0.2, 0.4], start=1):
        tracker.update(
            model=LinearModel(weight=float(epoch)),
            criterion=SingleScoreCriterion(score=score),
            epoch=epoch,
        )
    assert tracker.best_epoch == 2
    assert tracker.best_score == 0.2
    assert tracker.best_model_state["linear.weight"].item() == 2.0


def test_best_model_state_valid_after_further_training() -> None:
    tracker = LowestScoreTracker()
    model = LinearModel(weight=1.0)
    tracker.update(model=model, criterion=SingleScoreCriterion(score=0.5), epoch=1)
    nn.init.constant_(tensor=model.linear.weight, val=9.0)
    assert tracker.best_model_state["linear.weight"].item() == 1.0
