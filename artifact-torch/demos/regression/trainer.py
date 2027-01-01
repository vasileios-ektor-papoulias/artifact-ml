import torch
from artifact_torch.nn.early_stopping import EpochBoundStopper
from torch import optim

from demos.regression.config import DEVICE, LEARNING_RATE, N_EPOCHS
from demos.regression.model import MLPInput, MLPOutput, MLPRegressor
from demos.shared.fixed_length_trainer import FixedLengthTrainer


class HeartRateTrainer(FixedLengthTrainer[MLPRegressor, MLPInput, MLPOutput]):
    @staticmethod
    def _get_optimizer(model: MLPRegressor) -> optim.Optimizer:
        return optim.Adam(params=model.parameters(), lr=LEARNING_RATE)

    @staticmethod
    def _get_device() -> torch.device:
        return DEVICE

    @staticmethod
    def _get_early_stopper() -> EpochBoundStopper:
        return EpochBoundStopper(max_n_epochs=N_EPOCHS)
