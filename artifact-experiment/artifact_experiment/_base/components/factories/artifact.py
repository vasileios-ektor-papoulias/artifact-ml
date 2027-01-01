from abc import abstractmethod
from typing import Generic, TypeVar

from artifact_core.spi.artifact import ArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactRegistry, ArtifactType
from artifact_core.spi.resources import ArtifactResources, ResourceSpecProtocol
from artifact_core.typing import (
    Array,
    ArrayCollection,
    Plot,
    PlotCollection,
    Score,
    ScoreCollection,
)

from artifact_experiment._base.components.callbacks.artifact import (
    ArtifactArrayCallback,
    ArtifactArrayCollectionCallback,
    ArtifactPlotCallback,
    ArtifactPlotCollectionCallback,
    ArtifactScoreCallback,
    ArtifactScoreCollectionCallback,
)
from artifact_experiment._base.tracking.background.writer import TrackingQueueWriter

ArtifactResourcesT = TypeVar("ArtifactResourcesT", bound=ArtifactResources)
ResourceSpecProtocolT = TypeVar("ResourceSpecProtocolT", bound=ResourceSpecProtocol)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class ArtifactCallbackFactory(Generic[ArtifactResourcesT, ResourceSpecProtocolT]):
    @staticmethod
    @abstractmethod
    def _get_score_registry() -> type[
        ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, Score]
    ]: ...

    @staticmethod
    @abstractmethod
    def _get_array_registry() -> type[
        ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, Array]
    ]: ...

    @staticmethod
    @abstractmethod
    def _get_plot_registry() -> type[
        ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, Plot]
    ]: ...

    @staticmethod
    @abstractmethod
    def _get_score_collection_registry() -> type[
        ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, ScoreCollection]
    ]: ...

    @staticmethod
    @abstractmethod
    def _get_array_collection_registry() -> type[
        ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, ArrayCollection]
    ]: ...

    @staticmethod
    @abstractmethod
    def _get_plot_collection_registry() -> type[
        ArtifactRegistry[ArtifactResourcesT, ResourceSpecProtocolT, PlotCollection]
    ]: ...

    @classmethod
    def build_score_callback(
        cls,
        score_type: ArtifactType[ArtifactResourcesT, Score, ArtifactHyperparamsT],
        resource_spec: ResourceSpecProtocolT,
        writer: TrackingQueueWriter[Score] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ArtifactScoreCallback[ArtifactResourcesT, ResourceSpecProtocolT]:
        registry = cls._get_score_registry()
        artifact = registry.get(
            artifact_type=score_type, resource_spec=resource_spec, hyperparams=hyperparams
        )
        callback = ArtifactScoreCallback[ArtifactResourcesT, ResourceSpecProtocolT](
            base_key=score_type.name, artifact=artifact, writer=writer
        )
        return callback

    @classmethod
    def build_array_callback(
        cls,
        array_type: ArtifactType[ArtifactResourcesT, Array, ArtifactHyperparamsT],
        resource_spec: ResourceSpecProtocolT,
        writer: TrackingQueueWriter[Array] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ArtifactArrayCallback[ArtifactResourcesT, ResourceSpecProtocolT]:
        registry = cls._get_array_registry()
        artifact = registry.get(
            artifact_type=array_type, resource_spec=resource_spec, hyperparams=hyperparams
        )
        callback = ArtifactArrayCallback[ArtifactResourcesT, ResourceSpecProtocolT](
            base_key=array_type.name, artifact=artifact, writer=writer
        )
        return callback

    @classmethod
    def build_plot_callback(
        cls,
        plot_type: ArtifactType[ArtifactResourcesT, Plot, ArtifactHyperparamsT],
        resource_spec: ResourceSpecProtocolT,
        writer: TrackingQueueWriter[Plot] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ArtifactPlotCallback[ArtifactResourcesT, ResourceSpecProtocolT]:
        registry = cls._get_plot_registry()
        artifact = registry.get(
            artifact_type=plot_type, resource_spec=resource_spec, hyperparams=hyperparams
        )
        callback = ArtifactPlotCallback[ArtifactResourcesT, ResourceSpecProtocolT](
            base_key=plot_type.name, artifact=artifact, writer=writer
        )
        return callback

    @classmethod
    def build_score_collection_callback(
        cls,
        score_collection_type: ArtifactType[
            ArtifactResourcesT, ScoreCollection, ArtifactHyperparamsT
        ],
        resource_spec: ResourceSpecProtocolT,
        writer: TrackingQueueWriter[ScoreCollection] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ArtifactScoreCollectionCallback[ArtifactResourcesT, ResourceSpecProtocolT]:
        registry = cls._get_score_collection_registry()
        artifact = registry.get(
            artifact_type=score_collection_type,
            resource_spec=resource_spec,
            hyperparams=hyperparams,
        )
        callback = ArtifactScoreCollectionCallback[ArtifactResourcesT, ResourceSpecProtocolT](
            base_key=score_collection_type.name, artifact=artifact, writer=writer
        )
        return callback

    @classmethod
    def build_array_collection_callback(
        cls,
        array_collection_type: ArtifactType[
            ArtifactResourcesT, ArrayCollection, ArtifactHyperparamsT
        ],
        resource_spec: ResourceSpecProtocolT,
        writer: TrackingQueueWriter[ArrayCollection] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ArtifactArrayCollectionCallback[ArtifactResourcesT, ResourceSpecProtocolT]:
        registry = cls._get_array_collection_registry()
        artifact = registry.get(
            artifact_type=array_collection_type,
            resource_spec=resource_spec,
            hyperparams=hyperparams,
        )
        callback = ArtifactArrayCollectionCallback[ArtifactResourcesT, ResourceSpecProtocolT](
            base_key=array_collection_type.name, artifact=artifact, writer=writer
        )
        return callback

    @classmethod
    def build_plot_collection_callback(
        cls,
        plot_collection_type: ArtifactType[
            ArtifactResourcesT, PlotCollection, ArtifactHyperparamsT
        ],
        resource_spec: ResourceSpecProtocolT,
        writer: TrackingQueueWriter[PlotCollection] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ArtifactPlotCollectionCallback[ArtifactResourcesT, ResourceSpecProtocolT]:
        registry = cls._get_plot_collection_registry()
        artifact = registry.get(
            artifact_type=plot_collection_type, resource_spec=resource_spec, hyperparams=hyperparams
        )
        callback = ArtifactPlotCollectionCallback[ArtifactResourcesT, ResourceSpecProtocolT](
            base_key=plot_collection_type.name, artifact=artifact, writer=writer
        )
        return callback
