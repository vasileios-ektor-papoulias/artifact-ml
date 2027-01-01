from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Generic, Self, TypeVar

from artifact_core.spi.artifact import ArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactType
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
    ArtifactCallback,
    ArtifactCallbackResources,
    ArtifactPlotCallback,
    ArtifactPlotCollectionCallback,
    ArtifactScoreCallback,
    ArtifactScoreCollectionCallback,
)
from artifact_experiment._base.components.callbacks.export import ExportCallback
from artifact_experiment._base.components.factories.artifact import ArtifactCallbackFactory
from artifact_experiment._base.components.handler_suites.artifact import (
    ArtifactCallbackHandlerSuite,
)
from artifact_experiment._base.components.plans.base import CallbackExecutionPlan, PlanBuildContext
from artifact_experiment._base.components.plans.hyperparams_override import (
    AnyArtifactType,
    HyperparamsOverride,
)
from artifact_experiment._base.components.resources.export import ExportCallbackResources
from artifact_experiment._base.primitives.data_split import DataSplit
from artifact_experiment._base.tracking.backend.client import TrackingClient

ResourceSpecProtocolTCov = TypeVar(
    "ResourceSpecProtocolTCov", bound=ResourceSpecProtocol, covariant=True
)


@dataclass(frozen=True)
class ArtifactPlanBuildContext(PlanBuildContext, Generic[ResourceSpecProtocolTCov]):
    resource_spec: ResourceSpecProtocolTCov


ArtifactResourcesTContr = TypeVar(
    "ArtifactResourcesTContr", bound=ArtifactResources, contravariant=True
)
ResourceSpecProtocolTContr = TypeVar(
    "ResourceSpecProtocolTContr", bound=ResourceSpecProtocol, contravariant=True
)
ResourceExportT = TypeVar("ResourceExportT")


class ArtifactPlan(
    CallbackExecutionPlan[
        ArtifactCallbackHandlerSuite[ArtifactResourcesTContr, ResourceSpecProtocolTContr],
        ArtifactCallback[ArtifactResourcesTContr, ResourceSpecProtocolTContr, Any],
        ArtifactCallbackResources[ArtifactResourcesTContr],
        ArtifactPlanBuildContext[ResourceSpecProtocolTContr],
    ],
    Generic[
        ArtifactResourcesTContr,
        ResourceSpecProtocolTContr,
        ResourceExportT,
    ],
):
    def __init__(
        self,
        handler_suite: ArtifactCallbackHandlerSuite[
            ArtifactResourcesTContr, ResourceSpecProtocolTContr
        ],
        context: ArtifactPlanBuildContext[ResourceSpecProtocolTContr],
    ):
        self._handler_suite = handler_suite
        self._context = context
        self._export_callback = self._get_export_callback(context=context)

    @classmethod
    def create(
        cls,
        resource_spec: ResourceSpecProtocolTContr,
        tracking_client: TrackingClient | None = None,
    ) -> Self:
        tracking_queue = tracking_client.queue if tracking_client is not None else None
        context = ArtifactPlanBuildContext(
            tracking_queue=tracking_queue, resource_spec=resource_spec
        )
        plan = cls.build(context=context)
        return plan

    @staticmethod
    @abstractmethod
    def _get_callback_factory() -> type[
        ArtifactCallbackFactory[ArtifactResourcesTContr, ResourceSpecProtocolTContr]
    ]: ...

    # Any: an artifact type is invariant in its hyperparameters, and a plan lists types of several.
    @staticmethod
    @abstractmethod
    def _get_score_types() -> Sequence[ArtifactType[ArtifactResourcesTContr, Score, Any]]: ...

    @staticmethod
    @abstractmethod
    def _get_array_types() -> Sequence[ArtifactType[ArtifactResourcesTContr, Array, Any]]: ...

    @staticmethod
    @abstractmethod
    def _get_plot_types() -> Sequence[ArtifactType[ArtifactResourcesTContr, Plot, Any]]: ...

    @staticmethod
    @abstractmethod
    def _get_score_collection_types() -> Sequence[
        ArtifactType[ArtifactResourcesTContr, ScoreCollection, Any]
    ]: ...

    @staticmethod
    @abstractmethod
    def _get_array_collection_types() -> Sequence[
        ArtifactType[ArtifactResourcesTContr, ArrayCollection, Any]
    ]: ...

    @staticmethod
    @abstractmethod
    def _get_plot_collection_types() -> Sequence[
        ArtifactType[ArtifactResourcesTContr, PlotCollection, Any]
    ]: ...

    @classmethod
    @abstractmethod
    def _get_export_callback(
        cls, context: ArtifactPlanBuildContext[ResourceSpecProtocolTContr]
    ) -> ExportCallback[ExportCallbackResources[ResourceExportT]] | None: ...

    @classmethod
    @abstractmethod
    def _get_export_resources(
        cls, resources: ArtifactCallbackResources[ArtifactResourcesTContr]
    ) -> ExportCallbackResources[ResourceExportT]: ...

    @staticmethod
    def _get_hyperparams_overrides() -> Sequence[HyperparamsOverride]:
        return []

    def execute(self, resources: ArtifactCallbackResources[ArtifactResourcesTContr]):
        super().execute(resources=resources)
        self._export_resources(resources=resources)

    def execute_artifacts(
        self, resources: ArtifactResourcesTContr, data_split: DataSplit | None = None
    ):
        callback_resources = ArtifactCallbackResources[ArtifactResourcesTContr](
            artifact_resources=resources, data_split=data_split
        )
        self.execute(resources=callback_resources)

    def _export_resources(self, resources: ArtifactCallbackResources[ArtifactResourcesTContr]):
        export_resources = self._get_export_resources(resources=resources)
        if self._export_callback is not None:
            self._export_callback.execute(resources=export_resources)

    @classmethod
    def _get_handler_suite(
        cls,
    ) -> type[ArtifactCallbackHandlerSuite[ArtifactResourcesTContr, ResourceSpecProtocolTContr]]:
        return ArtifactCallbackHandlerSuite

    @classmethod
    def _build_handler_suite(
        cls, context: ArtifactPlanBuildContext[ResourceSpecProtocolTContr]
    ) -> ArtifactCallbackHandlerSuite[ArtifactResourcesTContr, ResourceSpecProtocolTContr]:
        cls._require_overrides_within_plan()
        cls._require_one_override_per_artifact()
        return super()._build_handler_suite(context=context)

    @classmethod
    def _require_overrides_within_plan(cls) -> None:
        seq_artifact_types: Sequence[AnyArtifactType] = [
            *cls._get_score_types(),
            *cls._get_array_types(),
            *cls._get_plot_types(),
            *cls._get_score_collection_types(),
            *cls._get_array_collection_types(),
            *cls._get_plot_collection_types(),
        ]
        ls_outside_plan = [
            override.artifact_type
            for override in cls._get_hyperparams_overrides()
            if override.artifact_type not in seq_artifact_types
        ]
        if ls_outside_plan:
            raise ValueError(
                f"Hyperparams overrides for artifacts outside the plan: {ls_outside_plan}"
            )

    @classmethod
    def _require_one_override_per_artifact(cls) -> None:
        ls_overridden = [override.artifact_type for override in cls._get_hyperparams_overrides()]
        ls_repeated = [
            artifact_type
            for artifact_type in dict.fromkeys(ls_overridden)
            if ls_overridden.count(artifact_type) > 1
        ]
        if ls_repeated:
            raise ValueError(f"More than one hyperparams override for artifacts: {ls_repeated}")

    @classmethod
    def _get_score_callbacks(
        cls, context: ArtifactPlanBuildContext[ResourceSpecProtocolTContr]
    ) -> Sequence[ArtifactScoreCallback[ArtifactResourcesTContr, ResourceSpecProtocolTContr]]:
        callback_factory = cls._get_callback_factory()
        return [
            callback_factory.build_score_callback(
                score_type=score_type,
                resource_spec=context.resource_spec,
                writer=context.score_writer,
                hyperparams=cls._get_overriding_hyperparams(artifact_type=score_type),
            )
            for score_type in cls._get_score_types()
        ]

    @classmethod
    def _get_array_callbacks(
        cls, context: ArtifactPlanBuildContext[ResourceSpecProtocolTContr]
    ) -> Sequence[ArtifactArrayCallback[ArtifactResourcesTContr, ResourceSpecProtocolTContr]]:
        callback_factory = cls._get_callback_factory()
        return [
            callback_factory.build_array_callback(
                array_type=array_type,
                resource_spec=context.resource_spec,
                writer=context.array_writer,
                hyperparams=cls._get_overriding_hyperparams(artifact_type=array_type),
            )
            for array_type in cls._get_array_types()
        ]

    @classmethod
    def _get_plot_callbacks(
        cls, context: ArtifactPlanBuildContext[ResourceSpecProtocolTContr]
    ) -> Sequence[ArtifactPlotCallback[ArtifactResourcesTContr, ResourceSpecProtocolTContr]]:
        callback_factory = cls._get_callback_factory()
        return [
            callback_factory.build_plot_callback(
                plot_type=plot_type,
                resource_spec=context.resource_spec,
                writer=context.plot_writer,
                hyperparams=cls._get_overriding_hyperparams(artifact_type=plot_type),
            )
            for plot_type in cls._get_plot_types()
        ]

    @classmethod
    def _get_score_collection_callbacks(
        cls, context: ArtifactPlanBuildContext[ResourceSpecProtocolTContr]
    ) -> Sequence[
        ArtifactScoreCollectionCallback[ArtifactResourcesTContr, ResourceSpecProtocolTContr]
    ]:
        callback_factory = cls._get_callback_factory()
        return [
            callback_factory.build_score_collection_callback(
                score_collection_type=score_collection_type,
                resource_spec=context.resource_spec,
                writer=context.score_collection_writer,
                hyperparams=cls._get_overriding_hyperparams(artifact_type=score_collection_type),
            )
            for score_collection_type in cls._get_score_collection_types()
        ]

    @classmethod
    def _get_array_collection_callbacks(
        cls, context: ArtifactPlanBuildContext[ResourceSpecProtocolTContr]
    ) -> Sequence[
        ArtifactArrayCollectionCallback[ArtifactResourcesTContr, ResourceSpecProtocolTContr]
    ]:
        callback_factory = cls._get_callback_factory()
        return [
            callback_factory.build_array_collection_callback(
                array_collection_type=array_collection_type,
                resource_spec=context.resource_spec,
                writer=context.array_collection_writer,
                hyperparams=cls._get_overriding_hyperparams(artifact_type=array_collection_type),
            )
            for array_collection_type in cls._get_array_collection_types()
        ]

    @classmethod
    def _get_plot_collection_callbacks(
        cls, context: ArtifactPlanBuildContext[ResourceSpecProtocolTContr]
    ) -> Sequence[
        ArtifactPlotCollectionCallback[ArtifactResourcesTContr, ResourceSpecProtocolTContr]
    ]:
        callback_factory = cls._get_callback_factory()
        return [
            callback_factory.build_plot_collection_callback(
                plot_collection_type=plot_collection_type,
                resource_spec=context.resource_spec,
                writer=context.plot_collection_writer,
                hyperparams=cls._get_overriding_hyperparams(artifact_type=plot_collection_type),
            )
            for plot_collection_type in cls._get_plot_collection_types()
        ]

    @classmethod
    def _get_overriding_hyperparams(
        cls, artifact_type: AnyArtifactType
    ) -> ArtifactHyperparams | None:
        artifact_type_to_hyperparams = {
            override.artifact_type: override.hyperparams
            for override in cls._get_hyperparams_overrides()
        }
        return artifact_type_to_hyperparams.get(artifact_type)
