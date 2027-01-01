from abc import abstractmethod
from typing import Any, Generic, TypeVar

from artifact_core.multiclass_classification.spi import ClassSpecProtocol

from artifact_torch._base.components.routines.loader import DataLoaderRoutine
from artifact_torch._base.components.routines.train_diagnostics import TrainDiagnosticsRoutine
from artifact_torch._base.experiment.experiment import Experiment
from artifact_torch._base.model.io import ModelInput, ModelOutput
from artifact_torch._base.trainer.trainer import Trainer
from artifact_torch._domains.classification.model import ClassificationParams
from artifact_torch.multiclass_classification._model import MulticlassClassifier
from artifact_torch.multiclass_classification._routine import (
    MulticlassClassificationRoutine,
    MulticlassClassificationRoutineData,
)

MulticlassClassifierTContr = TypeVar(
    "MulticlassClassifierTContr", bound=MulticlassClassifier[Any, Any, Any, Any]
)
ModelInputTContr = TypeVar("ModelInputTContr", bound=ModelInput)
ModelOutputTContr = TypeVar("ModelOutputTContr", bound=ModelOutput)
ClassificationParamsTContr = TypeVar("ClassificationParamsTContr", bound=ClassificationParams)
ClassificationDataTContr = TypeVar("ClassificationDataTContr")
MulticlassClassificationExperimentT = TypeVar(
    "MulticlassClassificationExperimentT", bound="MulticlassClassificationExperiment"
)


class MulticlassClassificationExperiment(
    Experiment[
        MulticlassClassifierTContr,
        ModelInputTContr,
        ModelOutputTContr,
        MulticlassClassificationRoutineData[ClassificationDataTContr],
        ClassSpecProtocol,
    ],
    Generic[
        MulticlassClassifierTContr,
        ModelInputTContr,
        ModelOutputTContr,
        ClassificationParamsTContr,
        ClassificationDataTContr,
    ],
):
    @classmethod
    @abstractmethod
    def _get_trainer(
        cls,
    ) -> type[
        Trainer[
            MulticlassClassifierTContr,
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
        type[
            TrainDiagnosticsRoutine[MulticlassClassifierTContr, ModelInputTContr, ModelOutputTContr]
        ]
        | None
    ): ...

    @classmethod
    @abstractmethod
    def _get_loader_routine(
        cls,
    ) -> (
        type[DataLoaderRoutine[MulticlassClassifierTContr, ModelInputTContr, ModelOutputTContr]]
        | None
    ): ...

    @classmethod
    @abstractmethod
    def _get_artifact_routine(
        cls,
    ) -> (
        type[MulticlassClassificationRoutine[ClassificationParamsTContr, ClassificationDataTContr]]
        | None
    ): ...
