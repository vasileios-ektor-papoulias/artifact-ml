from dataclasses import dataclass

from artifact_core.spi.resources import ResourceSpecProtocol


@dataclass(frozen=True)
class DummyResourceSpec(ResourceSpecProtocol):
    scale: float
