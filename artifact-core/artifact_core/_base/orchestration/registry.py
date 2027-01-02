from abc import abstractmethod
from collections.abc import Mapping
from typing import Any, Generic, TypeVar

from artifact_core._base.core.artifact import Artifact
from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.core.resource_spec import ResourceSpecProtocol
from artifact_core._base.core.resources import ArtifactResources
from artifact_core._base.orchestration.registration import ArtifactRegistration
from artifact_core._base.orchestration.repository import ArtifactRepository
from artifact_core._base.orchestration.repository_reader import ArtifactRepositoryReader
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core._base.typing.artifact_result import ArtifactResult

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)

ArtifactResourcesT = TypeVar("ArtifactResourcesT", bound=ArtifactResources)
ResourceSpecProtocolT = TypeVar("ResourceSpecProtocolT", bound=ResourceSpecProtocol)
ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)


class ArtifactRegistry(Generic[ArtifactResourcesT, ResourceSpecProtocolT, ArtifactResultT]):
    _artifact_repository: ArtifactRepository[
        ArtifactResourcesT, ArtifactResultT, ResourceSpecProtocolT
    ] = {}
    _artifact_configurations: Mapping[str, Mapping[str, Any]] = {}

    @classmethod
    @abstractmethod
    def _get_artifact_configurations(cls) -> Mapping[str, Mapping[str, Any]]: ...

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._artifact_repository = {}
        cls._artifact_configurations = {}

    @classmethod
    def get(
        cls,
        artifact_type: ArtifactType[ArtifactResourcesT, ArtifactResultT, ArtifactHyperparamsT],
        resource_spec: ResourceSpecProtocolT,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Artifact[ArtifactResourcesT, ResourceSpecProtocolT, ArtifactHyperparamsT, ArtifactResultT]:
        if hyperparams is None and not cls._artifact_configurations:
            cls._artifact_configurations = cls._read_artifact_configurations()
        return ArtifactRepositoryReader[
            ArtifactResourcesT, ResourceSpecProtocolT, ArtifactResultT
        ].get(
            artifact_type=artifact_type,
            resource_spec=resource_spec,
            artifact_repository=cls._artifact_repository,
            artifact_configurations=cls._artifact_configurations,
            hyperparams=hyperparams,
        )

    @classmethod
    def register_artifact(
        cls, artifact_type: ArtifactType[ArtifactResourcesT, ArtifactResultT, ArtifactHyperparamsT]
    ) -> ArtifactRegistration[ResourceSpecProtocolT, ArtifactHyperparamsT]:
        return ArtifactRegistration[ResourceSpecProtocolT, ArtifactHyperparamsT](
            artifact_type=artifact_type, repository=cls._artifact_repository
        )

    @classmethod
    def _read_artifact_configurations(cls) -> Mapping[str, Mapping[str, Any]]:
        configurations = cls._get_artifact_configurations()
        # A subclass can take over the configurations of its parent without its artifacts.
        ls_registered = sorted(
            {
                artifact_type.name
                for registry in cls.__mro__
                for artifact_type in vars(registry).get("_artifact_repository", {})
            }
        )
        ls_unknown = [name for name in configurations if name not in ls_registered]
        if ls_unknown:
            raise ValueError(
                f"The configuration holds artifacts that are not registered with {cls.__name__}: "
                f"{ls_unknown}. Registered artifacts: {ls_registered}"
            )
        return configurations
