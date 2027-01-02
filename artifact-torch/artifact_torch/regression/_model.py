from abc import abstractmethod
from typing import Generic, TypeVar

from artifact_core.regression.collections import TargetStore

from artifact_torch._base.model.io import ModelInput, ModelOutput
from artifact_torch._domains.regression.model import GenericRegressor, RegressionParams

ModelInputTContr = TypeVar("ModelInputTContr", bound=ModelInput, contravariant=True)
ModelOutputTCov = TypeVar("ModelOutputTCov", bound=ModelOutput, covariant=True)
RegressionParamsTContr = TypeVar(
    "RegressionParamsTContr", bound=RegressionParams, contravariant=True
)
RegressionDataTContr = TypeVar("RegressionDataTContr", contravariant=True)


class Regressor(
    GenericRegressor[
        ModelInputTContr,
        ModelOutputTCov,
        RegressionParamsTContr,
        RegressionDataTContr,
        TargetStore,
    ],
    Generic[ModelInputTContr, ModelOutputTCov, RegressionParamsTContr, RegressionDataTContr],
):
    @abstractmethod
    def forward(self, model_input: ModelInputTContr, *args, **kwargs) -> ModelOutputTCov: ...

    @abstractmethod
    def predict(
        self, data: RegressionDataTContr, params: RegressionParamsTContr
    ) -> TargetStore: ...
