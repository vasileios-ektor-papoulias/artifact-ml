from typing import TypeVar

from artifact_core.spi.artifact import Artifact, ArtifactHyperparams
from artifact_core.typing import ArtifactResult

from tests._support.dummy.resource_spec import DummyResourceSpec
from tests._support.dummy.resources import DummyArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)
ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)


class DummyArtifact(
    Artifact[DummyArtifactResources, DummyResourceSpec, ArtifactHyperparamsT, ArtifactResultT]
):
    def _validate(self, resources: DummyArtifactResources) -> DummyArtifactResources:
        return resources
