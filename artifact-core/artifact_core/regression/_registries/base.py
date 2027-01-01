from typing import TypeVar

from artifact_core._base.orchestration.registry import ArtifactRegistry
from artifact_core._base.typing.artifact_result import ArtifactResult
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core.regression._resources import RegressionArtifactResources

ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)


RegressionArtifactRegistry = ArtifactRegistry[
    RegressionArtifactResources, TargetSpecProtocol, ArtifactResultT
]
