from typing import Any

import torch
from artifact_torch.nn import Model, Trainer
from artifact_torch.nn.early_stopping import EpochBoundStopper, StopperUpdateData
from artifact_torch.nn.model_tracking import SingleScoreCriterion, SingleScoreTracker
from torch import optim

from tests._support.models import PairInput, PairOutput

LEARNING_RATE = 0.1


class LowestScoreTracker(SingleScoreTracker):
    @staticmethod
    def _new_score_is_best(new_score: float, best_score: float) -> bool:
        return new_score < best_score

    @staticmethod
    def _get_initial_best_score() -> float:
        return float("inf")


class TwoEpochTrainer(
    Trainer[Model[Any, Any], PairInput, PairOutput, StopperUpdateData, SingleScoreCriterion]
):
    @staticmethod
    def _get_optimizer(model: Model[Any, Any]) -> optim.Optimizer:
        return optim.SGD(params=model.parameters(), lr=LEARNING_RATE)

    @staticmethod
    def _get_scheduler(optimizer: optim.Optimizer) -> optim.lr_scheduler.LRScheduler | None:
        return None

    @staticmethod
    def _get_device() -> torch.device:
        return torch.device("cpu")

    @staticmethod
    def _get_checkpoint_period() -> int | None:
        return None

    @staticmethod
    def _get_early_stopper() -> EpochBoundStopper:
        return EpochBoundStopper(max_n_epochs=2)

    def _get_stopper_update_data(self) -> StopperUpdateData:
        return StopperUpdateData(n_epochs_elapsed=self.n_epochs_elapsed)

    @staticmethod
    def _get_model_tracker() -> SingleScoreTracker | None:
        return None

    def _get_model_tracking_criterion(self) -> SingleScoreCriterion | None:
        return None


class ScheduledTrainer(TwoEpochTrainer):
    @staticmethod
    def _get_scheduler(optimizer: optim.Optimizer) -> optim.lr_scheduler.LRScheduler | None:
        return optim.lr_scheduler.StepLR(optimizer=optimizer, step_size=1, gamma=0.5)


class EveryEpochCheckpointTrainer(TwoEpochTrainer):
    @staticmethod
    def _get_checkpoint_period() -> int | None:
        return 1


class FullTrainer(ScheduledTrainer):
    @staticmethod
    def _get_checkpoint_period() -> int | None:
        return 2

    @staticmethod
    def _get_model_tracker() -> SingleScoreTracker | None:
        return LowestScoreTracker()

    def _get_model_tracking_criterion(self) -> SingleScoreCriterion | None:
        return SingleScoreCriterion(score=self.epoch_scores["LOSS_EPOCH"].iloc[-1])


class UntrackableTrainer(TwoEpochTrainer):
    @staticmethod
    def _get_model_tracker() -> SingleScoreTracker | None:
        return LowestScoreTracker()
