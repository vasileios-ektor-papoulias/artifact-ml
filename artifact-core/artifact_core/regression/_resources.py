from collections.abc import Mapping
from typing import Self, TypeVar

from artifact_core._domains.regression.resources import GenericRegressionArtifactResources
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core._libs.resource_specs.regression.spec import TargetSpec
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core._utils.collections.entity_store import IdentifierType

IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)

RegressionArtifactResourcesBase = GenericRegressionArtifactResources[TargetStore]


class RegressionArtifactResources(RegressionArtifactResourcesBase):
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
        return cls.from_stores(
            true_store=TargetStore(target_spec=target_spec, id_to_value=true),
            predicted_store=TargetStore(target_spec=target_spec, id_to_value=predicted),
        )

    @classmethod
    def from_stores(cls, true_store: TargetStore, predicted_store: TargetStore) -> Self:
        return cls(true_store=true_store, predicted_store=predicted_store)
