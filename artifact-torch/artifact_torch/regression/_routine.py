from abc import abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from artifact_core.regression.collections import TargetStore
from artifact_core.regression.spi import (
    RegressionArtifactResources,
    TargetSpecProtocol,
)
from artifact_experiment.regression import RegressionPlan
from artifact_experiment.tracking import DataSplit

from artifact_torch._base.components.routines.artifact import (
    ArtifactRoutine,
    ArtifactRoutineData,
    ArtifactRoutineHyperparams,
)
from artifact_torch._domains.regression.model import RegressionParams
from artifact_torch.regression._model import Regressor

RegressionParamsTCov = TypeVar("RegressionParamsTCov", bound=RegressionParams, covariant=True)


@dataclass
class RegressionRoutineHyperparams(ArtifactRoutineHyperparams, Generic[RegressionParamsTCov]):
    regression_params: RegressionParamsTCov


RegressionDataTCov = TypeVar("RegressionDataTCov", covariant=True)


@dataclass
class RegressionRoutineData(ArtifactRoutineData, Generic[RegressionDataTCov]):
    true_store: TargetStore
    regression_data: RegressionDataTCov


RegressionDataTContr = TypeVar("RegressionDataTContr", contravariant=True)


class RegressionRoutine(
    ArtifactRoutine[
        Regressor[Any, Any, RegressionParamsTCov, Any],
        RegressionRoutineData[RegressionDataTContr],
        RegressionRoutineHyperparams[RegressionParamsTCov],
        RegressionArtifactResources,
        TargetSpecProtocol,
    ],
    Generic[RegressionParamsTCov, RegressionDataTContr],
):
    @classmethod
    @abstractmethod
    def _get_period(
        cls,
        data_split: DataSplit,
    ) -> int | None: ...

    @classmethod
    @abstractmethod
    def _get_artifact_plan(cls, data_split: DataSplit) -> type[RegressionPlan] | None: ...

    @classmethod
    @abstractmethod
    def _get_regression_params(cls) -> RegressionParamsTCov: ...

    @classmethod
    def _get_hyperparams(
        cls,
    ) -> RegressionRoutineHyperparams[RegressionParamsTCov]:
        regression_params = cls._get_regression_params()
        hyperparams = RegressionRoutineHyperparams[RegressionParamsTCov](
            regression_params=regression_params
        )
        return hyperparams

    def _generate_artifact_resources(
        self,
        model: Regressor[Any, Any, RegressionParamsTCov, Any],
        data_splits: Sequence[DataSplit],
    ) -> Mapping[DataSplit, RegressionArtifactResources]:
        resources_by_split = {}
        for data_split in data_splits:
            predicted_store = model.predict(
                data=self._data[data_split].regression_data,
                params=self._hyperparams.regression_params,
            )
            resources = RegressionArtifactResources(
                true_store=self._data[data_split].true_store,
                predicted_store=predicted_store,
            )
            resources_by_split[data_split] = resources
        return resources_by_split
