from typing import Any, Never, TypeVar

from artifact_core.spi.artifact import ArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactType
from artifact_core.typing import ArtifactResult

# An artifact type is invariant in its hyperparameters, so no type but Any covers several of them.
AnyArtifactType = ArtifactType[Never, ArtifactResult, Any]

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


# No dataclass: the constructor alone is generic, so a list holds the overrides of all artifacts.
class HyperparamsOverride:
    def __init__(
        self,
        *,
        artifact_type: ArtifactType[Never, ArtifactResult, ArtifactHyperparamsT],
        hyperparams: ArtifactHyperparamsT,
    ):
        if hyperparams is None:
            raise TypeError(
                f"A hyperparams override for artifact {artifact_type.name} takes the "
                "hyperparams to compute it with, got None"
            )
        self._artifact_type = artifact_type
        self._hyperparams = hyperparams

    @property
    def artifact_type(self) -> AnyArtifactType:
        return self._artifact_type

    @property
    def hyperparams(self) -> ArtifactHyperparams:
        return self._hyperparams
