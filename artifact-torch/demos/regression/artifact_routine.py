import pandas as pd
from artifact_experiment.tracking import DataSplit
from artifact_torch.regression import (
    RegressionParams,
    RegressionRoutine,
)

from demos.regression.artifact_plan import HeartRatePlan
from demos.regression.config import VALIDATION_PERIOD


class HeartRateRoutine(RegressionRoutine[RegressionParams, pd.DataFrame]):
    @classmethod
    def _get_period(cls, data_split: DataSplit) -> int | None:
        return VALIDATION_PERIOD

    @classmethod
    def _get_artifact_plan(cls, data_split: DataSplit) -> type[HeartRatePlan] | None:
        return HeartRatePlan

    @classmethod
    def _get_regression_params(cls) -> RegressionParams:
        return RegressionParams()
