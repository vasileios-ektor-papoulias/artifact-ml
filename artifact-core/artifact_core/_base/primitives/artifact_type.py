from collections.abc import Callable
from enum import Enum
from typing import Any, Protocol, Self, TypeVar

from artifact_core._base.primitives.artifact_key import ArtifactKey

ArtifactKeyT = TypeVar("ArtifactKeyT", bound=ArtifactKey[Any])
ArtifactKeyTCov = TypeVar("ArtifactKeyTCov", bound=ArtifactKey[Any], covariant=True)

ArtifactTypeTCov = TypeVar("ArtifactTypeTCov", covariant=True)


class KeyedArtifactType(Protocol[ArtifactTypeTCov, ArtifactKeyTCov]):
    @property
    def member(self) -> ArtifactTypeTCov: ...

    @property
    def name(self) -> str: ...

    @property
    def value(self) -> ArtifactKeyTCov: ...


class ArtifactType(Enum):
    @property
    def member(self) -> Self:
        return self

    @property
    def has_artifact_key(self) -> bool:
        return isinstance(self.value, ArtifactKey)

    @property
    def artifact_key(self: KeyedArtifactType[Any, ArtifactKeyT]) -> ArtifactKeyT:
        if not isinstance(self.value, ArtifactKey):
            raise ValueError(f"Artifact type {self.name} has no artifact key")
        return self.value

    def __reduce_ex__(self, proto: Any) -> tuple[Callable[..., Any], tuple[type[Enum], str]]:
        # Artifact keys are compared by identity, so members are pickled by name.
        return getattr, (self.__class__, self.name)
