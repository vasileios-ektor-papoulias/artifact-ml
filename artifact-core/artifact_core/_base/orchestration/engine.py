from abc import ABC, abstractmethod
from typing import Any, Generic, Mapping, Optional, Type, TypeVar, Union, overload

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.core.resource_spec import ResourceSpecProtocol
from artifact_core._base.core.resources import ArtifactResources
from artifact_core._base.orchestration.registry import ArtifactRegistry, ArtifactType
from artifact_core._base.primitives.artifact_key import ArtifactKey
from artifact_core._base.primitives.artifact_type import KeyedArtifactType
from artifact_core._base.typing.artifact_result import (
    Array,
    ArrayCollection,
    Plot,
    PlotCollection,
    Score,
    ScoreCollection,
)

ScoreTypeT = TypeVar("ScoreTypeT", bound=ArtifactType)
ArrayTypeT = TypeVar("ArrayTypeT", bound=ArtifactType)
PlotTypeT = TypeVar("PlotTypeT", bound=ArtifactType)
ScoreCollectionTypeT = TypeVar("ScoreCollectionTypeT", bound=ArtifactType)
ArrayCollectionTypeT = TypeVar("ArrayCollectionTypeT", bound=ArtifactType)
PlotCollectionTypeT = TypeVar("PlotCollectionTypeT", bound=ArtifactType)
ArtifactResourcesT = TypeVar("ArtifactResourcesT", bound=ArtifactResources)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)
ResourceSpecProtocolT = TypeVar("ResourceSpecProtocolT", bound=ResourceSpecProtocol)
ArtifactEngineT = TypeVar("ArtifactEngineT", bound="ArtifactEngine")


class ArtifactEngine(
    ABC,
    Generic[
        ArtifactResourcesT,
        ResourceSpecProtocolT,
        ScoreTypeT,
        ArrayTypeT,
        PlotTypeT,
        ScoreCollectionTypeT,
        ArrayCollectionTypeT,
        PlotCollectionTypeT,
    ],
):
    def __init__(
        self,
        resource_spec: ResourceSpecProtocolT,
        score_registry: Type[
            ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, ScoreTypeT, Score]
        ],
        array_registry: Type[
            ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, ArrayTypeT, Array]
        ],
        plot_registry: Type[
            ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, PlotTypeT, Plot]
        ],
        score_collection_registry: Type[
            ArtifactRegistry[
                ArtifactResourcesT, ResourceSpecProtocolT, ScoreCollectionTypeT, ScoreCollection
            ]
        ],
        array_collection_registry: Type[
            ArtifactRegistry[
                ArtifactResourcesT, ResourceSpecProtocolT, ArrayCollectionTypeT, ArrayCollection
            ]
        ],
        plot_collection_registry: Type[
            ArtifactRegistry[
                ArtifactResourcesT, ResourceSpecProtocolT, PlotCollectionTypeT, PlotCollection
            ]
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
    def build(cls: Type[ArtifactEngineT], resource_spec: ResourceSpecProtocolT) -> ArtifactEngineT:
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
    ) -> Type[ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, ScoreTypeT, Score]]: ...

    @classmethod
    @abstractmethod
    def _get_array_registry(
        cls,
    ) -> Type[ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, ArrayTypeT, Array]]: ...

    @classmethod
    @abstractmethod
    def _get_plot_registry(
        cls,
    ) -> Type[ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, PlotTypeT, Plot]]: ...

    @classmethod
    @abstractmethod
    def _get_score_collection_registry(
        cls,
    ) -> Type[
        ArtifactRegistry[
            ArtifactResourcesT, ResourceSpecProtocolT, ScoreCollectionTypeT, ScoreCollection
        ]
    ]: ...

    @classmethod
    @abstractmethod
    def _get_array_collection_registry(
        cls,
    ) -> Type[
        ArtifactRegistry[
            ArtifactResourcesT, ResourceSpecProtocolT, ArrayCollectionTypeT, ArrayCollection
        ]
    ]: ...

    @classmethod
    @abstractmethod
    def _get_plot_collection_registry(
        cls,
    ) -> Type[
        ArtifactRegistry[
            ArtifactResourcesT, ResourceSpecProtocolT, PlotCollectionTypeT, PlotCollection
        ]
    ]: ...

    @overload
    def produce_score(
        self,
        score_type: KeyedArtifactType[ScoreTypeT, ArtifactKey[ArtifactHyperparamsT]],
        resources: ArtifactResourcesT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> Score: ...

    @overload
    def produce_score(
        self,
        score_type: str,
        resources: ArtifactResourcesT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Score: ...

    @overload
    def produce_score(
        self,
        score_type: Union[ScoreTypeT, str],
        resources: ArtifactResourcesT,
        *,
        hyperparams: None = None,
    ) -> Score: ...

    def produce_score(
        self,
        score_type: Any,
        resources: ArtifactResourcesT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Score:
        artifact = self._score_registry.get(
            artifact_type=score_type,
            resource_spec=self._resource_spec,
            hyperparams=hyperparams,
        )
        return artifact.compute(resources=resources)

    @overload
    def produce_array(
        self,
        array_type: KeyedArtifactType[ArrayTypeT, ArtifactKey[ArtifactHyperparamsT]],
        resources: ArtifactResourcesT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> Array: ...

    @overload
    def produce_array(
        self,
        array_type: str,
        resources: ArtifactResourcesT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Array: ...

    @overload
    def produce_array(
        self,
        array_type: Union[ArrayTypeT, str],
        resources: ArtifactResourcesT,
        *,
        hyperparams: None = None,
    ) -> Array: ...

    def produce_array(
        self,
        array_type: Any,
        resources: ArtifactResourcesT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Array:
        artifact = self._array_registry.get(
            artifact_type=array_type,
            resource_spec=self._resource_spec,
            hyperparams=hyperparams,
        )
        return artifact.compute(resources=resources)

    @overload
    def produce_plot(
        self,
        plot_type: KeyedArtifactType[PlotTypeT, ArtifactKey[ArtifactHyperparamsT]],
        resources: ArtifactResourcesT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> Plot: ...

    @overload
    def produce_plot(
        self,
        plot_type: str,
        resources: ArtifactResourcesT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Plot: ...

    @overload
    def produce_plot(
        self,
        plot_type: Union[PlotTypeT, str],
        resources: ArtifactResourcesT,
        *,
        hyperparams: None = None,
    ) -> Plot: ...

    def produce_plot(
        self,
        plot_type: Any,
        resources: ArtifactResourcesT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Plot:
        artifact = self._plot_registry.get(
            artifact_type=plot_type,
            resource_spec=self._resource_spec,
            hyperparams=hyperparams,
        )
        return artifact.compute(resources=resources)

    @overload
    def produce_score_collection(
        self,
        score_collection_type: KeyedArtifactType[
            ScoreCollectionTypeT, ArtifactKey[ArtifactHyperparamsT]
        ],
        resources: ArtifactResourcesT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> ScoreCollection: ...

    @overload
    def produce_score_collection(
        self,
        score_collection_type: str,
        resources: ArtifactResourcesT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> ScoreCollection: ...

    @overload
    def produce_score_collection(
        self,
        score_collection_type: Union[ScoreCollectionTypeT, str],
        resources: ArtifactResourcesT,
        *,
        hyperparams: None = None,
    ) -> ScoreCollection: ...

    def produce_score_collection(
        self,
        score_collection_type: Any,
        resources: ArtifactResourcesT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> ScoreCollection:
        artifact = self._score_collection_registry.get(
            artifact_type=score_collection_type,
            resource_spec=self._resource_spec,
            hyperparams=hyperparams,
        )
        return artifact.compute(resources=resources)

    @overload
    def produce_array_collection(
        self,
        array_collection_type: KeyedArtifactType[
            ArrayCollectionTypeT, ArtifactKey[ArtifactHyperparamsT]
        ],
        resources: ArtifactResourcesT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> ArrayCollection: ...

    @overload
    def produce_array_collection(
        self,
        array_collection_type: str,
        resources: ArtifactResourcesT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> ArrayCollection: ...

    @overload
    def produce_array_collection(
        self,
        array_collection_type: Union[ArrayCollectionTypeT, str],
        resources: ArtifactResourcesT,
        *,
        hyperparams: None = None,
    ) -> ArrayCollection: ...

    def produce_array_collection(
        self,
        array_collection_type: Any,
        resources: ArtifactResourcesT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> ArrayCollection:
        artifact = self._array_collection_registry.get(
            artifact_type=array_collection_type,
            resource_spec=self._resource_spec,
            hyperparams=hyperparams,
        )
        return artifact.compute(resources=resources)

    @overload
    def produce_plot_collection(
        self,
        plot_collection_type: KeyedArtifactType[
            PlotCollectionTypeT, ArtifactKey[ArtifactHyperparamsT]
        ],
        resources: ArtifactResourcesT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> PlotCollection: ...

    @overload
    def produce_plot_collection(
        self,
        plot_collection_type: str,
        resources: ArtifactResourcesT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> PlotCollection: ...

    @overload
    def produce_plot_collection(
        self,
        plot_collection_type: Union[PlotCollectionTypeT, str],
        resources: ArtifactResourcesT,
        *,
        hyperparams: None = None,
    ) -> PlotCollection: ...

    def produce_plot_collection(
        self,
        plot_collection_type: Any,
        resources: ArtifactResourcesT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> PlotCollection:
        artifact = self._plot_collection_registry.get(
            artifact_type=plot_collection_type,
            resource_spec=self._resource_spec,
            hyperparams=hyperparams,
        )
        return artifact.compute(resources=resources)
