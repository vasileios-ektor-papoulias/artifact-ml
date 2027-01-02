from typing import TypeVar

from artifact_core._base.orchestration.registry import ArtifactRegistry
from artifact_core._base.typing.artifact_result import ArtifactResult
from artifact_core._domains.regression.resources import GenericRegressionArtifactResources
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core._libs.resources.regression.target_store import TargetStore

TargetStoreT = TypeVar("TargetStoreT", bound=TargetStore)
TargetSpecProtocolT = TypeVar("TargetSpecProtocolT", bound=TargetSpecProtocol)
ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)


GenericRegressionArtifactRegistry = ArtifactRegistry[
    GenericRegressionArtifactResources[TargetStoreT], TargetSpecProtocolT, ArtifactResultT
]
