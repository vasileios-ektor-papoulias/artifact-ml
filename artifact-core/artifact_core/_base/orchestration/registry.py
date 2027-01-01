from abc import abstractmethod
from collections.abc import Callable, Mapping
from typing import Any, Generic, TypeVar, overload

from artifact_core._base.core.artifact import Artifact
from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.core.resource_spec import ResourceSpecProtocol
from artifact_core._base.core.resources import ArtifactResources
from artifact_core._base.orchestration.repository import (
    ArtifactHyperparamsRepository,
    ArtifactRepository,
)
from artifact_core._base.orchestration.repository_reader import ArtifactRepositoryReader
from artifact_core._base.orchestration.repository_writer import ArtifactRepositoryWriter
from artifact_core._base.primitives.artifact_key import ArtifactKey
from artifact_core._base.primitives.artifact_type import ArtifactType, KeyedArtifactType
from artifact_core._base.typing.artifact_result import ArtifactResult

ArtifactT = TypeVar("ArtifactT", bound=Artifact[Any, Any, Any, Any])
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)

ArtifactResourcesT = TypeVar("ArtifactResourcesT", bound=ArtifactResources)
ResourceSpecProtocolT = TypeVar("ResourceSpecProtocolT", bound=ResourceSpecProtocol)
ArtifactTypeT = TypeVar("ArtifactTypeT", bound=ArtifactType)
ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)


class ArtifactRegistry(
    Generic[ArtifactResourcesT, ResourceSpecProtocolT, ArtifactTypeT, ArtifactResultT]
):
    _artifact_repository: ArtifactRepository[
        ArtifactResourcesT, ResourceSpecProtocolT, ArtifactResultT
    ] = {}
    _artifact_hyperparams_repository: ArtifactHyperparamsRepository = {}
    _artifact_configurations: Mapping[str, Mapping[str, Any]] = {}

    @classmethod
    @abstractmethod
    def _get_artifact_configurations(cls) -> Mapping[str, Mapping[str, Any]]: ...

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._artifact_repository = {}
        cls._artifact_hyperparams_repository = {}

    @classmethod
    def get(
        cls,
        artifact_type: ArtifactTypeT | str,
        resource_spec: ResourceSpecProtocolT,
        hyperparams: ArtifactHyperparams | Mapping[str, Any] | None = None,
    ) -> Artifact[ArtifactResourcesT, ResourceSpecProtocolT, ArtifactHyperparams, ArtifactResultT]:
        if hyperparams is None and not cls._artifact_configurations:
            cls._artifact_configurations = cls._get_artifact_configurations()
        return ArtifactRepositoryReader[
            ArtifactResourcesT, ResourceSpecProtocolT, ArtifactTypeT, ArtifactResultT
        ].get(
            artifact_type=artifact_type,
            resource_spec=resource_spec,
            artifact_repository=cls._artifact_repository,
            artifact_hyperparams_repository=cls._artifact_hyperparams_repository,
            artifact_configurations=cls._artifact_configurations,
            hyperparams=hyperparams,
        )

    @overload
    @classmethod
    def register_artifact(
        cls, artifact_type: KeyedArtifactType[ArtifactTypeT, ArtifactKey[ArtifactHyperparamsT]]
    ) -> Callable[
        [
            type[
                Artifact[
                    ArtifactResourcesT, ResourceSpecProtocolT, ArtifactHyperparamsT, ArtifactResultT
                ]
            ]
        ],
        type[
            Artifact[
                ArtifactResourcesT, ResourceSpecProtocolT, ArtifactHyperparamsT, ArtifactResultT
            ]
        ],
    ]: ...

    @overload
    @classmethod
    def register_artifact(
        cls, artifact_type: ArtifactTypeT
    ) -> Callable[[type[ArtifactT]], type[ArtifactT]]: ...

    @classmethod
    def register_artifact(cls, artifact_type: Any) -> Callable[[type[Any]], type[Any]]:
        cls._register_key_hyperparams(artifact_type=artifact_type)
        return ArtifactRepositoryWriter[
            ArtifactResourcesT, ResourceSpecProtocolT, ArtifactTypeT, ArtifactResultT
        ].put_artifact(artifact_type=artifact_type, repository=cls._artifact_repository)

    @classmethod
    def register_artifact_hyperparams(
        cls, artifact_type: ArtifactTypeT
    ) -> Callable[[type[ArtifactHyperparamsT]], type[ArtifactHyperparamsT]]:
        return ArtifactRepositoryWriter[
            ArtifactResourcesT, ResourceSpecProtocolT, ArtifactTypeT, ArtifactResultT
        ].put_artifact_hyperparams(
            artifact_type=artifact_type, repository=cls._artifact_hyperparams_repository
        )

    @classmethod
    def register_custom_artifact(
        cls, artifact_type: str
    ) -> Callable[[type[ArtifactT]], type[ArtifactT]]:
        return ArtifactRepositoryWriter[
            ArtifactResourcesT, ResourceSpecProtocolT, ArtifactTypeT, ArtifactResultT
        ].put_artifact(artifact_type=artifact_type, repository=cls._artifact_repository)

    @classmethod
    def register_custom_artifact_hyperparams(
        cls, artifact_type: str
    ) -> Callable[[type[ArtifactHyperparamsT]], type[ArtifactHyperparamsT]]:
        return ArtifactRepositoryWriter[
            ArtifactResourcesT, ResourceSpecProtocolT, ArtifactTypeT, ArtifactResultT
        ].put_artifact_hyperparams(
            artifact_type=artifact_type, repository=cls._artifact_hyperparams_repository
        )

    @classmethod
    def _register_key_hyperparams(cls, artifact_type: ArtifactTypeT) -> None:
        if artifact_type.has_artifact_key:
            decorator = cls.register_artifact_hyperparams(artifact_type=artifact_type)
            decorator(artifact_type.artifact_key.hyperparams_class)
