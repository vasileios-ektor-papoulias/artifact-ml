import torch
from artifact_torch.nn import Trainer
from artifact_torch.nn.early_stopping import EpochBoundStopper, StopperUpdateData
from artifact_torch.nn.model_tracking import ModelTracker, ModelTrackingCriterion
from torch import optim

from demos.regression.config import DEVICE, LEARNING_RATE, N_EPOCHS
from demos.regression.model import MLPInput, MLPOutput, MLPRegressor


class HeartRateTrainer(
    Trainer[MLPRegressor, MLPInput, MLPOutput, StopperUpdateData, ModelTrackingCriterion]
):
    @staticmethod
    def _get_optimizer(model: MLPRegressor) -> optim.Optimizer:
        return optim.Adam(params=model.parameters(), lr=LEARNING_RATE)

    @staticmethod
    def _get_scheduler(optimizer: optim.Optimizer) -> optim.lr_scheduler.LRScheduler | None:
        return None

    @staticmethod
    def _get_device() -> torch.device:
        return DEVICE

    @staticmethod
    def _get_checkpoint_period() -> int | None:
        return None

    @staticmethod
    def _get_model_tracker() -> ModelTracker[ModelTrackingCriterion] | None:
        return None

    def _get_model_tracking_criterion(self) -> ModelTrackingCriterion | None:
        return None

    @staticmethod
    def _get_early_stopper() -> EpochBoundStopper:
        return EpochBoundStopper(max_n_epochs=N_EPOCHS)

    def _get_stopper_update_data(self) -> StopperUpdateData:
        return StopperUpdateData(n_epochs_elapsed=self.n_epochs_elapsed)
