from typing import TypeVar

from artifact_core._base.typing.artifact_result import ArtifactResult
from artifact_core._domains.regression.registry import GenericRegressionArtifactRegistry
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core._libs.resources.regression.target_store import TargetStore

ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)


RegressionArtifactRegistry = GenericRegressionArtifactRegistry[
    TargetStore, TargetSpecProtocol, ArtifactResultT
]
