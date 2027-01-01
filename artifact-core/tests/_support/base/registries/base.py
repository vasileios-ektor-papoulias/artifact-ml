from typing import TypeVar

from artifact_core._base.orchestration.registry import (
    ArtifactRegistry,
)
from artifact_core._base.typing.artifact_result import ArtifactResult

from tests._support.base.resource_spec import DummyResourceSpec
from tests._support.base.resources import DummyArtifactResources

ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)


DummyArtifactRegistry = ArtifactRegistry[DummyArtifactResources, DummyResourceSpec, ArtifactResultT]
