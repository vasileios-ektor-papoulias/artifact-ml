from typing import Any

import torch
from artifact_torch.binary_classification import BinaryClassifier
from artifact_torch.nn import Trainer
from artifact_torch.nn.early_stopping import EarlyStopper, EpochBoundStopper, StopperUpdateData
from artifact_torch.nn.model_tracking import ModelTracker, ModelTrackingCriterion
from torch import optim

from demos.binary_classification.config.constants import (
    CHECKPOINT_PERIOD,
    DEVICE,
    LEARNING_RATE,
    MAX_N_EPOCHS,
)
from demos.binary_classification.contracts.workflow import WorkflowInput, WorkflowOutput


class DemoTrainer(
    Trainer[
        BinaryClassifier[Any, Any, Any, Any],
        WorkflowInput,
        WorkflowOutput,
        StopperUpdateData,
        ModelTrackingCriterion,
    ]
):
    @staticmethod
    def _get_optimizer(
        model: BinaryClassifier[Any, Any, Any, Any],
    ) -> optim.Optimizer:
        return optim.Adam(params=model.parameters(), lr=LEARNING_RATE)

    @staticmethod
    def _get_scheduler(
        optimizer: optim.Optimizer,
    ) -> optim.lr_scheduler.LRScheduler | None:
        _ = optimizer
        return None

    @staticmethod
    def _get_device() -> torch.device:
        return DEVICE

    @staticmethod
    def _get_checkpoint_period() -> int | None:
        return CHECKPOINT_PERIOD

    @staticmethod
    def _get_model_tracker() -> ModelTracker[ModelTrackingCriterion] | None:
        return None

    def _get_model_tracking_criterion(self) -> ModelTrackingCriterion | None:
        return None

    @staticmethod
    def _get_early_stopper() -> EarlyStopper[StopperUpdateData]:
        return EpochBoundStopper(max_n_epochs=MAX_N_EPOCHS)

    def _get_stopper_update_data(self) -> StopperUpdateData:
        return StopperUpdateData(n_epochs_elapsed=self.n_epochs_elapsed)
