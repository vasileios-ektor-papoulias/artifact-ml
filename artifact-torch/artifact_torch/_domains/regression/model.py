from abc import abstractmethod
from typing import Generic, TypedDict, TypeVar

from artifact_core.regression.collections import TargetStore

from artifact_torch._base.model.base import Model
from artifact_torch._base.model.io import ModelInput, ModelOutput


class RegressionParams(TypedDict):
    pass


ModelInputTContr = TypeVar("ModelInputTContr", bound=ModelInput, contravariant=True)
ModelOutputTCov = TypeVar("ModelOutputTCov", bound=ModelOutput, covariant=True)
RegressionParamsTContr = TypeVar(
    "RegressionParamsTContr", bound=RegressionParams, contravariant=True
)
RegressionDataTContr = TypeVar("RegressionDataTContr", contravariant=True)
TargetStoreTCov = TypeVar("TargetStoreTCov", bound=TargetStore, covariant=True)


class GenericRegressor(
    Model[ModelInputTContr, ModelOutputTCov],
    Generic[
        ModelInputTContr,
        ModelOutputTCov,
        RegressionParamsTContr,
        RegressionDataTContr,
        TargetStoreTCov,
    ],
):
    @abstractmethod
    def forward(self, model_input: ModelInputTContr, *args, **kwargs) -> ModelOutputTCov: ...

    @abstractmethod
    def predict(
        self, data: RegressionDataTContr, params: RegressionParamsTContr
    ) -> TargetStoreTCov: ...
