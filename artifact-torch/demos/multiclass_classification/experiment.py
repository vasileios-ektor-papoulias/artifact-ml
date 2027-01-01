import pandas as pd
from artifact_torch.multiclass_classification import (
    ClassificationParams,
    MulticlassClassificationExperiment,
)
from artifact_torch.nn.routines import TrainDiagnosticsRoutine

from demos.multiclass_classification.artifact_routine import ChestPainRoutine
from demos.multiclass_classification.loss_routine import LossRoutine
from demos.multiclass_classification.model import MLPClassifier, MLPInput, MLPOutput
from demos.multiclass_classification.trainer import ChestPainTrainer


class ChestPainExperiment(
    MulticlassClassificationExperiment[
        MLPClassifier, MLPInput, MLPOutput, ClassificationParams, pd.DataFrame
    ]
):
    @classmethod
    def _get_trainer(cls) -> type[ChestPainTrainer]:
        return ChestPainTrainer

    @classmethod
    def _get_train_diagnostics_routine(
        cls,
    ) -> type[TrainDiagnosticsRoutine[MLPClassifier, MLPInput, MLPOutput]] | None:
        return None

    @classmethod
    def _get_loader_routine(cls) -> type[LossRoutine] | None:
        return LossRoutine

    @classmethod
    def _get_artifact_routine(cls) -> type[ChestPainRoutine] | None:
        return ChestPainRoutine
