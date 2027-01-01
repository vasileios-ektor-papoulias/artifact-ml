from typing import TypeVar

from artifact_core.spi.orchestration import ArtifactRegistry, ArtifactType
from artifact_core.typing import ArtifactResult

from tests._base.dummy.resource_spec import DummyResourceSpec
from tests._base.dummy.resources import DummyArtifactResources

ArtifactTypeT = TypeVar("ArtifactTypeT", bound=ArtifactType)
ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)

DummyArtifactRegistry = ArtifactRegistry[
    DummyArtifactResources, DummyResourceSpec, ArtifactTypeT, ArtifactResultT
]
