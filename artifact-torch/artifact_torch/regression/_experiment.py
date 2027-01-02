from abc import abstractmethod
from typing import Any, Generic, TypeVar

from artifact_core.regression.spi import TargetSpecProtocol

from artifact_torch._base.components.routines.loader import DataLoaderRoutine
from artifact_torch._base.components.routines.train_diagnostics import TrainDiagnosticsRoutine
from artifact_torch._base.experiment.experiment import Experiment
from artifact_torch._base.model.io import ModelInput, ModelOutput
from artifact_torch._base.trainer.trainer import Trainer
from artifact_torch._domains.regression.model import RegressionParams
from artifact_torch.regression._model import Regressor
from artifact_torch.regression._routine import (
    RegressionRoutine,
    RegressionRoutineData,
)

RegressorTContr = TypeVar("RegressorTContr", bound=Regressor[Any, Any, Any, Any])
ModelInputTContr = TypeVar("ModelInputTContr", bound=ModelInput)
ModelOutputTContr = TypeVar("ModelOutputTContr", bound=ModelOutput)
RegressionParamsTContr = TypeVar("RegressionParamsTContr", bound=RegressionParams)
RegressionDataTContr = TypeVar("RegressionDataTContr")


class RegressionExperiment(
    Experiment[
        RegressorTContr,
        ModelInputTContr,
        ModelOutputTContr,
        RegressionRoutineData[RegressionDataTContr],
        TargetSpecProtocol,
    ],
    Generic[
        RegressorTContr,
        ModelInputTContr,
        ModelOutputTContr,
        RegressionParamsTContr,
        RegressionDataTContr,
    ],
):
    @classmethod
    @abstractmethod
    def _get_trainer(
        cls,
    ) -> type[
        Trainer[
            RegressorTContr,
            ModelInputTContr,
            ModelOutputTContr,
            Any,
            Any,
        ]
    ]: ...

    @classmethod
    @abstractmethod
    def _get_train_diagnostics_routine(
        cls,
    ) -> (
        type[TrainDiagnosticsRoutine[RegressorTContr, ModelInputTContr, ModelOutputTContr]] | None
    ): ...

    @classmethod
    @abstractmethod
    def _get_loader_routine(
        cls,
    ) -> type[DataLoaderRoutine[RegressorTContr, ModelInputTContr, ModelOutputTContr]] | None: ...

    @classmethod
    @abstractmethod
    def _get_artifact_routine(
        cls,
    ) -> type[RegressionRoutine[RegressionParamsTContr, RegressionDataTContr]] | None: ...
