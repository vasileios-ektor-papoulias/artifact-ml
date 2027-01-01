from typing import Any, TypeVar

from artifact_torch.nn import Model, ModelInput, ModelOutput, Trainer
from artifact_torch.nn.early_stopping import StopperUpdateData
from artifact_torch.nn.model_tracking import ModelTracker, ModelTrackingCriterion
from torch import optim

# Any: the inputs and outputs of the model are the trainer's own type parameters.
ModelT = TypeVar("ModelT", bound=Model[Any, Any])
ModelInputT = TypeVar("ModelInputT", bound=ModelInput)
ModelOutputT = TypeVar("ModelOutputT", bound=ModelOutput)


class FixedLengthTrainer(
    Trainer[ModelT, ModelInputT, ModelOutputT, StopperUpdateData, ModelTrackingCriterion]
):
    @staticmethod
    def _get_scheduler(optimizer: optim.Optimizer) -> optim.lr_scheduler.LRScheduler | None:
        return None

    @staticmethod
    def _get_checkpoint_period() -> int | None:
        return None

    @staticmethod
    def _get_model_tracker() -> ModelTracker[ModelTrackingCriterion] | None:
        return None

    def _get_model_tracking_criterion(self) -> ModelTrackingCriterion | None:
        return None

    def _get_stopper_update_data(self) -> StopperUpdateData:
        return StopperUpdateData(n_epochs_elapsed=self.n_epochs_elapsed)
