from abc import abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from artifact_core.multiclass_classification.collections import MulticlassClassStore
from artifact_core.multiclass_classification.spi import (
    ClassSpecProtocol,
    MulticlassClassificationArtifactResources,
)
from artifact_experiment.multiclass_classification import MulticlassClassificationPlan
from artifact_experiment.tracking import DataSplit

from artifact_torch._base.components.routines.artifact import (
    ArtifactRoutine,
    ArtifactRoutineData,
    ArtifactRoutineHyperparams,
)
from artifact_torch._domains.classification.model import ClassificationParams
from artifact_torch.multiclass_classification._model import MulticlassClassifier

ClassificationParamsTCov = TypeVar(
    "ClassificationParamsTCov", bound=ClassificationParams, covariant=True
)


@dataclass
class MulticlassClassificationRoutineHyperparams(
    ArtifactRoutineHyperparams, Generic[ClassificationParamsTCov]
):
    classification_params: ClassificationParamsTCov


ClassificationDataTCov = TypeVar("ClassificationDataTCov", covariant=True)


@dataclass
class MulticlassClassificationRoutineData(ArtifactRoutineData, Generic[ClassificationDataTCov]):
    true_class_store: MulticlassClassStore
    classification_data: ClassificationDataTCov


ClassificationDataTContr = TypeVar("ClassificationDataTContr", contravariant=True)
MulticlassClassificationRoutineT = TypeVar(
    "MulticlassClassificationRoutineT", bound="MulticlassClassificationRoutine"
)


class MulticlassClassificationRoutine(
    ArtifactRoutine[
        MulticlassClassifier[Any, Any, ClassificationParamsTCov, Any],
        MulticlassClassificationRoutineData[ClassificationDataTContr],
        MulticlassClassificationRoutineHyperparams[ClassificationParamsTCov],
        MulticlassClassificationArtifactResources,
        ClassSpecProtocol,
    ],
    Generic[ClassificationParamsTCov, ClassificationDataTContr],
):
    @classmethod
    @abstractmethod
    def _get_period(
        cls,
        data_split: DataSplit,
    ) -> int | None: ...

    @classmethod
    @abstractmethod
    def _get_artifact_plan(
        cls, data_split: DataSplit
    ) -> type[MulticlassClassificationPlan] | None: ...

    @classmethod
    @abstractmethod
    def _get_classification_params(cls) -> ClassificationParamsTCov: ...

    @classmethod
    def _get_hyperparams(
        cls,
    ) -> MulticlassClassificationRoutineHyperparams[ClassificationParamsTCov]:
        classification_params = cls._get_classification_params()
        hyperparams = MulticlassClassificationRoutineHyperparams[ClassificationParamsTCov](
            classification_params=classification_params
        )
        return hyperparams

    def _generate_artifact_resources(
        self,
        model: MulticlassClassifier[Any, Any, ClassificationParamsTCov, Any],
        data_splits: Sequence[DataSplit],
    ) -> Mapping[DataSplit, MulticlassClassificationArtifactResources]:
        resources_by_split = {}
        for data_split in data_splits:
            classification_results = model.classify(
                data=self._data[data_split].classification_data,
                params=self._hyperparams.classification_params,
            )
            resources = MulticlassClassificationArtifactResources.from_stores(
                true_class_store=self._data[data_split].true_class_store,
                classification_results=classification_results,
            )
            resources_by_split[data_split] = resources
        return resources_by_split
