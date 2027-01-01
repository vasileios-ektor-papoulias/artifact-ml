import pandas as pd
from artifact_torch.nn.routines import TrainDiagnosticsRoutine
from artifact_torch.regression import (
    RegressionExperiment,
    RegressionParams,
)

from demos.regression.artifact_routine import HeartRateRoutine
from demos.regression.loss_routine import LossRoutine
from demos.regression.model import MLPInput, MLPOutput, MLPRegressor
from demos.regression.trainer import HeartRateTrainer


class HeartRateExperiment(
    RegressionExperiment[MLPRegressor, MLPInput, MLPOutput, RegressionParams, pd.DataFrame]
):
    @classmethod
    def _get_trainer(cls) -> type[HeartRateTrainer]:
        return HeartRateTrainer

    @classmethod
    def _get_train_diagnostics_routine(
        cls,
    ) -> type[TrainDiagnosticsRoutine[MLPRegressor, MLPInput, MLPOutput]] | None:
        return None

    @classmethod
    def _get_loader_routine(cls) -> type[LossRoutine] | None:
        return LossRoutine

    @classmethod
    def _get_artifact_routine(cls) -> type[HeartRateRoutine] | None:
        return HeartRateRoutine
