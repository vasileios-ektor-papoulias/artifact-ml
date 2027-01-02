from collections.abc import Mapping
from typing import Self, TypeVar

from artifact_core.regression.collections import TargetStore
from artifact_core.regression.spi import RegressionArtifactResources, TargetSpecProtocol
from artifact_core.typing import IdentifierType

from artifact_experiment._domains.regression.callback_resources import (
    GenericRegressionCallbackResources,
)

IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)


class RegressionCallbackResources(GenericRegressionCallbackResources[RegressionArtifactResources]):
    @classmethod
    def build(
        cls,
        true: Mapping[IdentifierT, float],
        predicted: Mapping[IdentifierT, float],
        target_name: str | None = None,
    ) -> Self:
        artifact_resources = RegressionArtifactResources.build(
            true=true, predicted=predicted, target_name=target_name
        )
        callback_resources = cls(artifact_resources=artifact_resources)
        return callback_resources

    @classmethod
    def from_spec(
        cls,
        target_spec: TargetSpecProtocol,
        true: Mapping[IdentifierT, float],
        predicted: Mapping[IdentifierT, float],
    ) -> Self:
        artifact_resources = RegressionArtifactResources.from_spec(
            target_spec=target_spec, true=true, predicted=predicted
        )
        callback_resources = cls(artifact_resources=artifact_resources)
        return callback_resources

    @classmethod
    def from_stores(cls, true_store: TargetStore, predicted_store: TargetStore) -> Self:
        artifact_resources = RegressionArtifactResources(
            true_store=true_store, predicted_store=predicted_store
        )
        callback_resources = cls(artifact_resources=artifact_resources)
        return callback_resources
