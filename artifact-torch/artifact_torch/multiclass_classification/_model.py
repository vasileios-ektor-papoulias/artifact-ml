from abc import abstractmethod
from typing import Generic, TypeVar

from artifact_core.multiclass_classification.collections import MulticlassClassificationResults

from artifact_torch._base.model.io import ModelInput, ModelOutput
from artifact_torch._domains.classification.model import ClassificationParams, Classifier

ModelInputTContr = TypeVar("ModelInputTContr", bound=ModelInput, contravariant=True)
ModelOutputTCov = TypeVar("ModelOutputTCov", bound=ModelOutput, covariant=True)
ClassificationParamsTContr = TypeVar(
    "ClassificationParamsTContr", bound=ClassificationParams, contravariant=True
)
ClassificationDataTContr = TypeVar("ClassificationDataTContr", contravariant=True)


class MulticlassClassifier(
    Classifier[
        ModelInputTContr,
        ModelOutputTCov,
        ClassificationParamsTContr,
        ClassificationDataTContr,
        MulticlassClassificationResults,
    ],
    Generic[
        ModelInputTContr, ModelOutputTCov, ClassificationParamsTContr, ClassificationDataTContr
    ],
):
    @abstractmethod
    def forward(self, model_input: ModelInputTContr, *args, **kwargs) -> ModelOutputTCov: ...

    @abstractmethod
    def classify(
        self, data: ClassificationDataTContr, params: ClassificationParamsTContr
    ) -> MulticlassClassificationResults: ...
