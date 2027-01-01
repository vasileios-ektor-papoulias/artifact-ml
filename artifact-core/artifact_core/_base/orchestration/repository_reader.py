from collections.abc import Mapping
from typing import Any, Generic, TypeVar

from artifact_core._base.core.artifact import Artifact
from artifact_core._base.core.hyperparams import (
    NO_ARTIFACT_HYPERPARAMS,
    ArtifactHyperparams,
    NoArtifactHyperparams,
)
from artifact_core._base.core.resource_spec import ResourceSpecProtocol
from artifact_core._base.core.resources import ArtifactResources
from artifact_core._base.orchestration.name_formatter import ArtifactNameFormatter
from artifact_core._base.orchestration.repository import (
    ArtifactHyperparamsRepository,
    ArtifactRepository,
)
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core._base.typing.artifact_result import ArtifactResult

ArtifactResourcesT = TypeVar("ArtifactResourcesT", bound=ArtifactResources)
ResourceSpecProtocolT = TypeVar("ResourceSpecProtocolT", bound=ResourceSpecProtocol)
ArtifactTypeT = TypeVar("ArtifactTypeT", bound=ArtifactType)
ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)


class ArtifactRepositoryReader(
    Generic[ArtifactResourcesT, ResourceSpecProtocolT, ArtifactTypeT, ArtifactResultT]
):
    @classmethod
    def get(
        cls,
        artifact_type: ArtifactTypeT | str,
        resource_spec: ResourceSpecProtocolT,
        artifact_repository: ArtifactRepository,
        artifact_hyperparams_repository: ArtifactHyperparamsRepository,
        artifact_configurations: Mapping[str, Mapping[str, Any]],
        hyperparams: ArtifactHyperparams | Mapping[str, Any] | None = None,
    ) -> Artifact[ArtifactResourcesT, ResourceSpecProtocolT, ArtifactHyperparams, ArtifactResultT]:
        name = ArtifactNameFormatter.get_artifact_name(artifact_type=artifact_type)
        return cls._get(
            name=name,
            resource_spec=resource_spec,
            artifact_repository=artifact_repository,
            artifact_hyperparams_repository=artifact_hyperparams_repository,
            artifact_configurations=artifact_configurations,
            hyperparams=hyperparams,
        )

    @classmethod
    def _get(
        cls,
        name: str,
        resource_spec: ResourceSpecProtocolT,
        artifact_repository: ArtifactRepository,
        artifact_hyperparams_repository: ArtifactHyperparamsRepository,
        artifact_configurations: Mapping[str, Mapping[str, Any]],
        hyperparams: ArtifactHyperparams | Mapping[str, Any] | None,
    ) -> Artifact[ArtifactResourcesT, ResourceSpecProtocolT, ArtifactHyperparams, ArtifactResultT]:
        artifact_class = cls._get_artifact_class(name=name, repository=artifact_repository)
        artifact_hyperparams_class = cls._get_artifact_hyperparams_class(
            name=name, repository=artifact_hyperparams_repository
        )
        artifact_hyperparams = cls._get_artifact_hyperparams(
            name=name,
            artifact_hyperparams_class=artifact_hyperparams_class,
            artifact_configurations=artifact_configurations,
            hyperparams=hyperparams,
        )
        artifact = artifact_class(resource_spec=resource_spec, hyperparams=artifact_hyperparams)
        return artifact

    @classmethod
    def _get_artifact_class(
        cls, name: str, repository: ArtifactRepository
    ) -> type[
        Artifact[ArtifactResourcesT, ResourceSpecProtocolT, ArtifactHyperparams, ArtifactResultT]
    ]:
        artifact_class = repository.get(name, None)
        if artifact_class is None:
            raise ValueError(f"Artifact {name} not registered")
        return artifact_class

    @classmethod
    def _get_artifact_hyperparams_class(
        cls, name: str, repository: ArtifactHyperparamsRepository
    ) -> type[ArtifactHyperparams]:
        artifact_hyperparams_class = repository.get(name, NoArtifactHyperparams)
        return artifact_hyperparams_class

    @classmethod
    def _get_artifact_hyperparams(
        cls,
        name: str,
        artifact_hyperparams_class: type[ArtifactHyperparams],
        artifact_configurations: Mapping[str, Mapping[str, Any]],
        hyperparams: ArtifactHyperparams | Mapping[str, Any] | None,
    ) -> ArtifactHyperparams:
        if isinstance(hyperparams, ArtifactHyperparams):
            cls._require_hyperparams_class(
                name=name,
                artifact_hyperparams_class=artifact_hyperparams_class,
                hyperparams=hyperparams,
            )
            return hyperparams
        if hyperparams is None:
            artifact_config = cls._get_artifact_config(
                name=name, artifact_configurations=artifact_configurations
            )
        elif artifact_hyperparams_class == NoArtifactHyperparams:
            raise ValueError(f"Artifact {name} takes no hyperparams, got {hyperparams}")
        else:
            artifact_config = hyperparams
        return cls._build_artifact_hyperparams(
            artifact_hyperparams_class=artifact_hyperparams_class, artifact_config=artifact_config
        )

    @classmethod
    def _get_artifact_config(
        cls, name: str, artifact_configurations: Mapping[str, Mapping[str, Any]]
    ) -> Mapping[str, Any] | None:
        artifact_config = artifact_configurations.get(name, None)
        return artifact_config

    @classmethod
    def _require_hyperparams_class(
        cls,
        name: str,
        artifact_hyperparams_class: type[ArtifactHyperparams],
        hyperparams: ArtifactHyperparams,
    ) -> None:
        if not isinstance(hyperparams, artifact_hyperparams_class):
            raise TypeError(
                f"Artifact {name} takes hyperparams of type "
                f"{cls._get_full_class_name(hyperparams_class=artifact_hyperparams_class)}, "
                f"got {cls._get_full_class_name(hyperparams_class=type(hyperparams))}"
            )

    @classmethod
    def _build_artifact_hyperparams(
        cls,
        artifact_hyperparams_class: type[ArtifactHyperparams],
        artifact_config: Mapping[str, Any] | None,
    ) -> ArtifactHyperparams:
        artifact_hyperparams: ArtifactHyperparams
        if artifact_hyperparams_class == NoArtifactHyperparams:
            artifact_hyperparams = NO_ARTIFACT_HYPERPARAMS
        elif artifact_config is None:
            raise ValueError(
                f"Missing config for hyperparams type {artifact_hyperparams_class.__name__}"
            )
        else:
            try:
                artifact_hyperparams = artifact_hyperparams_class.build(**artifact_config)
            except TypeError as e:
                raise ValueError(
                    f"Error instantiating '{artifact_hyperparams_class.__name__}'"
                    f"with arguments {artifact_config}: {e}"
                ) from e
        return artifact_hyperparams

    @staticmethod
    def _get_full_class_name(hyperparams_class: type[ArtifactHyperparams]) -> str:
        return f"{hyperparams_class.__module__}.{hyperparams_class.__qualname__}"
