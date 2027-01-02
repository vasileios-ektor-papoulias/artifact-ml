from collections.abc import Mapping
from dataclasses import dataclass
from typing import Generic, TypedDict, TypeVar

from artifact_core._base.core.resources import ArtifactResources
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resources.classification.class_store import ClassStore
from artifact_core._libs.resources.classification.classification_results import (
    ClassificationResults,
)
from artifact_core._libs.validation.shared.identifier_validator import IdentifierValidator

ClassStoreTCov = TypeVar("ClassStoreTCov", bound=ClassStore[ClassSpecProtocol], covariant=True)
ClassificationResultsTCov = TypeVar(
    "ClassificationResultsTCov", bound=ClassificationResults[ClassSpecProtocol], covariant=True
)


class ClassificationRecord(TypedDict):
    true: str | None
    predicted: str | None


@dataclass(frozen=True)
class ClassificationArtifactResources(
    ArtifactResources, Generic[ClassStoreTCov, ClassificationResultsTCov]
):
    true_class_store: ClassStoreTCov
    classification_results: ClassificationResultsTCov

    def serialize(self) -> Mapping[str, ClassificationRecord]:
        id_to_true = self.true_class_store.id_to_class_name
        id_to_predicted = self.classification_results.id_to_predicted_class
        ls_ids = [*id_to_true, *id_to_predicted]
        IdentifierValidator.require_distinct_text(ids=ls_ids)
        return {
            str(identifier): ClassificationRecord(
                true=id_to_true.get(identifier), predicted=id_to_predicted.get(identifier)
            )
            for identifier in ls_ids
        }
