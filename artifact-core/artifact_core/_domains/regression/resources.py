from collections.abc import Mapping
from dataclasses import dataclass
from typing import Generic, TypedDict, TypeVar

from artifact_core._base.core.resources import ArtifactResources
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core._libs.validation.shared.identifier_validator import IdentifierValidator

TargetStoreTCov = TypeVar("TargetStoreTCov", bound=TargetStore, covariant=True)


class GenericRegressionRecord(TypedDict):
    true: float | None
    predicted: float | None


@dataclass(frozen=True)
class GenericRegressionArtifactResources(ArtifactResources, Generic[TargetStoreTCov]):
    true_store: TargetStoreTCov
    predicted_store: TargetStoreTCov

    def serialize(self) -> Mapping[str, GenericRegressionRecord]:
        id_to_true = self.true_store.id_to_value
        id_to_predicted = self.predicted_store.id_to_value
        ls_ids = [*id_to_true, *id_to_predicted]
        IdentifierValidator.require_distinct_text(ids=ls_ids)
        return {
            str(identifier): GenericRegressionRecord(
                true=id_to_true.get(identifier), predicted=id_to_predicted.get(identifier)
            )
            for identifier in ls_ids
        }
