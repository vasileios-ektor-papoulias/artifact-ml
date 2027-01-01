import warnings
from collections.abc import Callable, Iterator
from typing import Any, Generic, TypeVar

from artifact_core._base.core.artifact import Artifact
from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.core.resource_spec import ResourceSpecProtocol
from artifact_core._base.orchestration.repository import ArtifactRepository
from artifact_core._base.primitives.artifact_type import AnyArtifactType, ArtifactType

ResourceSpecProtocolT = TypeVar("ResourceSpecProtocolT", bound=ResourceSpecProtocol)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)
ArtifactT = TypeVar("ArtifactT", bound=Artifact[Any, Any, Any, Any])


# The registry has matched the resources and the result; the specification and the hyperparameters
# are left to match with the artifact class.
class ArtifactRegistration(Generic[ResourceSpecProtocolT, ArtifactHyperparamsT]):
    def __init__(
        self,
        artifact_type: ArtifactType[Any, Any, ArtifactHyperparamsT],
        repository: ArtifactRepository[Any, Any, ResourceSpecProtocolT],
    ):
        self._artifact_type = artifact_type
        self._name = artifact_type.name
        self._repository = repository

    # The class is accepted by its constructor, so that checkers keep its own type.
    def __call__(
        self, artifact_class: Callable[[ResourceSpecProtocolT, ArtifactHyperparamsT], ArtifactT]
    ) -> type[ArtifactT]:
        if not isinstance(artifact_class, type):
            raise TypeError(f"Expected an artifact class, got {artifact_class!r}")
        for message in self._iter_conflicts(artifact_class=artifact_class):
            warnings.warn(message=message, category=UserWarning, stacklevel=2)
        self._repository.setdefault(self._artifact_type, artifact_class)
        return artifact_class

    def _iter_conflicts(self, artifact_class: type[object]) -> Iterator[str]:
        if self._repository.get(self._artifact_type, artifact_class) is not artifact_class:
            yield f"Artifact already registered for {self._artifact_type!r}"
        for registered_type in self._repository:
            if self._is_namesake(artifact_type=registered_type):
                yield (
                    f"Two artifact types are named {self._name}: "
                    f"{self._get_full_name(artifact_type=registered_type)} and "
                    f"{self._get_full_name(artifact_type=self._artifact_type)}"
                )

    def _is_namesake(self, artifact_type: AnyArtifactType) -> bool:
        return artifact_type is not self._artifact_type and artifact_type.name == self._name

    @staticmethod
    def _get_full_name(artifact_type: AnyArtifactType) -> str:
        return f"{artifact_type.catalog.__module__}.{artifact_type!r}"
