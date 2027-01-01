from collections.abc import Mapping
from dataclasses import dataclass
from typing import Generic, NotRequired, TypedDict, TypeVar

from artifact_core._base.core.resources import ArtifactResources
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resources.classification.class_store import ClassStore
from artifact_core._libs.resources.classification.classification_results import (
    ClassificationResults,
)

ClassStoreTCov = TypeVar("ClassStoreTCov", bound=ClassStore[ClassSpecProtocol], covariant=True)
ClassificationResultsTCov = TypeVar(
    "ClassificationResultsTCov", bound=ClassificationResults[ClassSpecProtocol], covariant=True
)


class ClassificationRecord(TypedDict):
    true: str | None
    predicted: str | None
    prob_pos: NotRequired[float | None]


@dataclass(frozen=True)
class ClassificationArtifactResources(
    ArtifactResources, Generic[ClassStoreTCov, ClassificationResultsTCov]
):
    true_class_store: ClassStoreTCov
    classification_results: ClassificationResultsTCov

    def serialize(self) -> Mapping[str, ClassificationRecord]:
        id_to_true = self.true_class_store.id_to_class_name
        true = {str(identifier): category for identifier, category in id_to_true.items()}
        id_to_predicted = self.classification_results.id_to_predicted_class
        predicted = {str(identifier): category for identifier, category in id_to_predicted.items()}
        dict_artifact_resources = {
            identifier: ClassificationRecord(
                true=true.get(identifier), predicted=predicted.get(identifier)
            )
            for identifier in set(true) | set(predicted)
        }
        return dict_artifact_resources
