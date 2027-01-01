from typing import TypeVar

from artifact_core.spi.orchestration import ArtifactRegistry, ArtifactType
from artifact_core.typing import ArtifactResult

from tests._support.dummy.resource_spec import DummyResourceSpec
from tests._support.dummy.resources import DummyArtifactResources

ArtifactTypeT = TypeVar("ArtifactTypeT", bound=ArtifactType)
ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)

DummyArtifactRegistry = ArtifactRegistry[
    DummyArtifactResources, DummyResourceSpec, ArtifactTypeT, ArtifactResultT
]
