from collections.abc import Mapping
from typing import Any, Generic, TypeVar

from artifact_core._base.core.artifact import Artifact
from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.core.resource_spec import ResourceSpecProtocol
from artifact_core._base.core.resources import ArtifactResources
from artifact_core._base.orchestration.repository import ArtifactRepository
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core._base.typing.artifact_result import ArtifactResult

ArtifactResourcesT = TypeVar("ArtifactResourcesT", bound=ArtifactResources)
ResourceSpecProtocolT = TypeVar("ResourceSpecProtocolT", bound=ResourceSpecProtocol)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)
ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)


class ArtifactRepositoryReader(Generic[ArtifactResourcesT, ResourceSpecProtocolT, ArtifactResultT]):
    @classmethod
    def get(
        cls,
        artifact_type: ArtifactType[ArtifactResourcesT, ArtifactResultT, ArtifactHyperparamsT],
        resource_spec: ResourceSpecProtocolT,
        artifact_repository: ArtifactRepository[
            ArtifactResourcesT, ArtifactResultT, ResourceSpecProtocolT
        ],
        artifact_configurations: Mapping[str, Mapping[str, Any]],
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Artifact[ArtifactResourcesT, ResourceSpecProtocolT, ArtifactHyperparamsT, ArtifactResultT]:
        artifact_name = artifact_type.name
        artifact_class = cls._get_artifact_class(
            artifact_type=artifact_type, artifact_repository=artifact_repository
        )
        if hyperparams is None:
            hyperparams = cls._build_hyperparams(
                hyperparams_class=artifact_type.hyperparams_class,
                artifact_config=artifact_configurations.get(artifact_name),
            )
        else:
            cls._require_hyperparams_class(artifact_type=artifact_type, hyperparams=hyperparams)
        return artifact_class(resource_spec=resource_spec, hyperparams=hyperparams)

    @classmethod
    def _get_artifact_class(
        cls,
        artifact_type: ArtifactType[ArtifactResourcesT, ArtifactResultT, ArtifactHyperparamsT],
        artifact_repository: ArtifactRepository[
            ArtifactResourcesT, ArtifactResultT, ResourceSpecProtocolT
        ],
    ) -> type[
        Artifact[ArtifactResourcesT, ResourceSpecProtocolT, ArtifactHyperparamsT, ArtifactResultT]
    ]:
        artifact_class = artifact_repository.get(artifact_type)
        if artifact_class is None:
            raise ValueError(f"Artifact {artifact_type.name} not registered")
        return artifact_class

    @classmethod
    def _build_hyperparams(
        cls,
        hyperparams_class: type[ArtifactHyperparamsT],
        artifact_config: Mapping[str, Any] | None,
    ) -> ArtifactHyperparamsT:
        if hyperparams_class is NoArtifactHyperparams:
            artifact_config = {}
        elif artifact_config is None:
            raise ValueError(f"Missing config for hyperparams type {hyperparams_class.__name__}")
        try:
            return hyperparams_class.build(**artifact_config)
        except TypeError as e:
            raise ValueError(
                f"Error instantiating '{hyperparams_class.__name__}' "
                f"with arguments {artifact_config}: {e}"
            ) from e

    @classmethod
    def _require_hyperparams_class(
        cls,
        artifact_type: ArtifactType[ArtifactResourcesT, ArtifactResultT, ArtifactHyperparamsT],
        hyperparams: ArtifactHyperparamsT,
    ) -> None:
        if not isinstance(hyperparams, artifact_type.hyperparams_class):
            raise TypeError(
                f"Artifact {artifact_type.name} takes hyperparams of type "
                f"{cls._get_full_class_name(hyperparams_class=artifact_type.hyperparams_class)}, "
                f"got {cls._get_full_class_name(hyperparams_class=type(hyperparams))}"
            )

    @staticmethod
    def _get_full_class_name(hyperparams_class: type[ArtifactHyperparams]) -> str:
        return f"{hyperparams_class.__module__}.{hyperparams_class.__qualname__}"
