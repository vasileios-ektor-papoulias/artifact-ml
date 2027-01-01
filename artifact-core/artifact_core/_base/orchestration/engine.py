from abc import ABC, abstractmethod
from typing import Generic, Self, TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.core.resource_spec import ResourceSpecProtocol
from artifact_core._base.core.resources import ArtifactResources
from artifact_core._base.orchestration.registry import ArtifactRegistry
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core._base.typing.artifact_result import (
    Array,
    ArrayCollection,
    Plot,
    PlotCollection,
    Score,
    ScoreCollection,
)

ArtifactResourcesT = TypeVar("ArtifactResourcesT", bound=ArtifactResources)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)
ResourceSpecProtocolT = TypeVar("ResourceSpecProtocolT", bound=ResourceSpecProtocol)


class ArtifactEngine(
    ABC,
    Generic[
        ArtifactResourcesT,
        ResourceSpecProtocolT,
    ],
):
    def __init__(
        self,
        resource_spec: ResourceSpecProtocolT,
        score_registry: type[ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, Score]],
        array_registry: type[ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, Array]],
        plot_registry: type[ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, Plot]],
        score_collection_registry: type[
            ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, ScoreCollection]
        ],
        array_collection_registry: type[
            ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, ArrayCollection]
        ],
        plot_collection_registry: type[
            ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, PlotCollection]
        ],
    ):
        self._resource_spec = resource_spec
        self._score_registry = score_registry
        self._array_registry = array_registry
        self._plot_registry = plot_registry
        self._score_collection_registry = score_collection_registry
        self._array_collection_registry = array_collection_registry
        self._plot_collection_registry = plot_collection_registry

    @classmethod
    def build(cls, resource_spec: ResourceSpecProtocolT) -> Self:
        return cls(
            resource_spec=resource_spec,
            score_registry=cls._get_score_registry(),
            array_registry=cls._get_array_registry(),
            plot_registry=cls._get_plot_registry(),
            score_collection_registry=cls._get_score_collection_registry(),
            array_collection_registry=cls._get_array_collection_registry(),
            plot_collection_registry=cls._get_plot_collection_registry(),
        )

    @property
    def resource_spec(self) -> ResourceSpecProtocolT:
        return self._resource_spec

    @classmethod
    @abstractmethod
    def _get_score_registry(
        cls,
    ) -> type[ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, Score]]: ...

    @classmethod
    @abstractmethod
    def _get_array_registry(
        cls,
    ) -> type[ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, Array]]: ...

    @classmethod
    @abstractmethod
    def _get_plot_registry(
        cls,
    ) -> type[ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, Plot]]: ...

    @classmethod
    @abstractmethod
    def _get_score_collection_registry(
        cls,
    ) -> type[ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, ScoreCollection]]: ...

    @classmethod
    @abstractmethod
    def _get_array_collection_registry(
        cls,
    ) -> type[ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, ArrayCollection]]: ...

    @classmethod
    @abstractmethod
    def _get_plot_collection_registry(
        cls,
    ) -> type[ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, PlotCollection]]: ...

    def produce_score(
        self,
        score_type: ArtifactType[ArtifactResourcesT, Score, ArtifactHyperparamsT],
        resources: ArtifactResourcesT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Score:
        artifact = self._score_registry.get(
            artifact_type=score_type,
            resource_spec=self._resource_spec,
            hyperparams=hyperparams,
        )
        return artifact.compute(resources=resources)

    def produce_array(
        self,
        array_type: ArtifactType[ArtifactResourcesT, Array, ArtifactHyperparamsT],
        resources: ArtifactResourcesT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Array:
        artifact = self._array_registry.get(
            artifact_type=array_type,
            resource_spec=self._resource_spec,
            hyperparams=hyperparams,
        )
        return artifact.compute(resources=resources)

    def produce_plot(
        self,
        plot_type: ArtifactType[ArtifactResourcesT, Plot, ArtifactHyperparamsT],
        resources: ArtifactResourcesT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Plot:
        artifact = self._plot_registry.get(
            artifact_type=plot_type,
            resource_spec=self._resource_spec,
            hyperparams=hyperparams,
        )
        return artifact.compute(resources=resources)

    def produce_score_collection(
        self,
        score_collection_type: ArtifactType[
            ArtifactResourcesT, ScoreCollection, ArtifactHyperparamsT
        ],
        resources: ArtifactResourcesT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ScoreCollection:
        artifact = self._score_collection_registry.get(
            artifact_type=score_collection_type,
            resource_spec=self._resource_spec,
            hyperparams=hyperparams,
        )
        return artifact.compute(resources=resources)

    def produce_array_collection(
        self,
        array_collection_type: ArtifactType[
            ArtifactResourcesT, ArrayCollection, ArtifactHyperparamsT
        ],
        resources: ArtifactResourcesT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ArrayCollection:
        artifact = self._array_collection_registry.get(
            artifact_type=array_collection_type,
            resource_spec=self._resource_spec,
            hyperparams=hyperparams,
        )
        return artifact.compute(resources=resources)

    def produce_plot_collection(
        self,
        plot_collection_type: ArtifactType[
            ArtifactResourcesT, PlotCollection, ArtifactHyperparamsT
        ],
        resources: ArtifactResourcesT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> PlotCollection:
        artifact = self._plot_collection_registry.get(
            artifact_type=plot_collection_type,
            resource_spec=self._resource_spec,
            hyperparams=hyperparams,
        )
        return artifact.compute(resources=resources)
