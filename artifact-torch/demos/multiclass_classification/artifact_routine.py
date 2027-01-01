import pandas as pd
from artifact_experiment.tracking import DataSplit
from artifact_torch.multiclass_classification import (
    ClassificationParams,
    MulticlassClassificationRoutine,
)

from demos.multiclass_classification.artifact_plan import ChestPainPlan
from demos.multiclass_classification.config import VALIDATION_PERIOD


class ChestPainRoutine(MulticlassClassificationRoutine[ClassificationParams, pd.DataFrame]):
    @classmethod
    def _get_period(cls, data_split: DataSplit) -> int | None:
        return VALIDATION_PERIOD

    @classmethod
    def _get_artifact_plan(cls, data_split: DataSplit) -> type[ChestPainPlan] | None:
        return ChestPainPlan

    @classmethod
    def _get_classification_params(cls) -> ClassificationParams:
        return ClassificationParams()
