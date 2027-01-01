from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self, TypedDict, TypeVar

from artifact_core._base.core.resources import ArtifactResources
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core._libs.resource_specs.regression.spec import TargetSpec
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core._utils.collections.entity_store import IdentifierType

IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)


class RegressionRecord(TypedDict):
    true: float | None
    predicted: float | None


@dataclass(frozen=True)
class RegressionArtifactResources(ArtifactResources):
    true_store: TargetStore
    predicted_store: TargetStore

    @classmethod
    def build(
        cls,
        true: Mapping[IdentifierT, float],
        predicted: Mapping[IdentifierT, float],
        target_name: str | None = None,
    ) -> Self:
        target_spec = TargetSpec(target_name=target_name)
        return cls.from_spec(target_spec=target_spec, true=true, predicted=predicted)

    @classmethod
    def from_spec(
        cls,
        target_spec: TargetSpecProtocol,
        true: Mapping[IdentifierT, float],
        predicted: Mapping[IdentifierT, float],
    ) -> Self:
        return cls(
            true_store=TargetStore(target_spec=target_spec, id_to_value=true),
            predicted_store=TargetStore(target_spec=target_spec, id_to_value=predicted),
        )

    def serialize(self) -> Mapping[str, RegressionRecord]:
        id_to_true = self.true_store.id_to_value
        id_to_predicted = self.predicted_store.id_to_value
        return {
            str(identifier): RegressionRecord(
                true=id_to_true.get(identifier), predicted=id_to_predicted.get(identifier)
            )
            for identifier in [*id_to_true, *id_to_predicted]
        }
