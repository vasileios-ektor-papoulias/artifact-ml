from dataclasses import dataclass

from artifact_core.spi.resources import ArtifactResources


@dataclass(frozen=True)
class DummyArtifactResources(ArtifactResources):
    x: float
