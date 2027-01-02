from collections.abc import Mapping
from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core._base.typing.artifact_result import (
    Array,
    ArrayCollection,
    Plot,
    PlotCollection,
    Score,
    ScoreCollection,
)
from artifact_core._domains.regression.engine import GenericRegressionEngine
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core._utils.collections.entity_store import IdentifierType
from artifact_core.regression._registries.array_collections import RegressionArrayCollectionRegistry
from artifact_core.regression._registries.arrays import RegressionArrayRegistry
from artifact_core.regression._registries.base import RegressionArtifactRegistry
from artifact_core.regression._registries.plot_collections import RegressionPlotCollectionRegistry
from artifact_core.regression._registries.plots import RegressionPlotRegistry
from artifact_core.regression._registries.score_collections import RegressionScoreCollectionRegistry
from artifact_core.regression._registries.scores import RegressionScoreRegistry
from artifact_core.regression._resources import (
    RegressionArtifactResources,
    RegressionArtifactResourcesBase,
)

IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class RegressionEngine(GenericRegressionEngine[TargetStore, TargetSpecProtocol]):
    def produce_regression_score(
        self,
        score_type: ArtifactType[RegressionArtifactResourcesBase, Score, ArtifactHyperparamsT],
        true: Mapping[IdentifierT, float],
        predicted: Mapping[IdentifierT, float],
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Score:
        resources = RegressionArtifactResources.from_spec(
            target_spec=self._resource_spec, true=true, predicted=predicted
        )
        return super().produce_score(
            score_type=score_type, resources=resources, hyperparams=hyperparams
        )

    def produce_regression_array(
        self,
        array_type: ArtifactType[RegressionArtifactResourcesBase, Array, ArtifactHyperparamsT],
        true: Mapping[IdentifierT, float],
        predicted: Mapping[IdentifierT, float],
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Array:
        resources = RegressionArtifactResources.from_spec(
            target_spec=self._resource_spec, true=true, predicted=predicted
        )
        return super().produce_array(
            array_type=array_type, resources=resources, hyperparams=hyperparams
        )

    def produce_regression_plot(
        self,
        plot_type: ArtifactType[RegressionArtifactResourcesBase, Plot, ArtifactHyperparamsT],
        true: Mapping[IdentifierT, float],
        predicted: Mapping[IdentifierT, float],
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Plot:
        resources = RegressionArtifactResources.from_spec(
            target_spec=self._resource_spec, true=true, predicted=predicted
        )
        return super().produce_plot(
            plot_type=plot_type, resources=resources, hyperparams=hyperparams
        )

    def produce_regression_score_collection(
        self,
        score_collection_type: ArtifactType[
            RegressionArtifactResourcesBase, ScoreCollection, ArtifactHyperparamsT
        ],
        true: Mapping[IdentifierT, float],
        predicted: Mapping[IdentifierT, float],
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ScoreCollection:
        resources = RegressionArtifactResources.from_spec(
            target_spec=self._resource_spec, true=true, predicted=predicted
        )
        return super().produce_score_collection(
            score_collection_type=score_collection_type,
            resources=resources,
            hyperparams=hyperparams,
        )

    def produce_regression_array_collection(
        self,
        array_collection_type: ArtifactType[
            RegressionArtifactResourcesBase, ArrayCollection, ArtifactHyperparamsT
        ],
        true: Mapping[IdentifierT, float],
        predicted: Mapping[IdentifierT, float],
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ArrayCollection:
        resources = RegressionArtifactResources.from_spec(
            target_spec=self._resource_spec, true=true, predicted=predicted
        )
        return super().produce_array_collection(
            array_collection_type=array_collection_type,
            resources=resources,
            hyperparams=hyperparams,
        )

    def produce_regression_plot_collection(
        self,
        plot_collection_type: ArtifactType[
            RegressionArtifactResourcesBase, PlotCollection, ArtifactHyperparamsT
        ],
        true: Mapping[IdentifierT, float],
        predicted: Mapping[IdentifierT, float],
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> PlotCollection:
        resources = RegressionArtifactResources.from_spec(
            target_spec=self._resource_spec, true=true, predicted=predicted
        )
        return super().produce_plot_collection(
            plot_collection_type=plot_collection_type, resources=resources, hyperparams=hyperparams
        )

    @classmethod
    def _get_score_registry(cls) -> type[RegressionArtifactRegistry[Score]]:
        return RegressionScoreRegistry

    @classmethod
    def _get_array_registry(cls) -> type[RegressionArtifactRegistry[Array]]:
        return RegressionArrayRegistry

    @classmethod
    def _get_plot_registry(cls) -> type[RegressionArtifactRegistry[Plot]]:
        return RegressionPlotRegistry

    @classmethod
    def _get_score_collection_registry(
        cls,
    ) -> type[RegressionArtifactRegistry[ScoreCollection]]:
        return RegressionScoreCollectionRegistry

    @classmethod
    def _get_array_collection_registry(
        cls,
    ) -> type[RegressionArtifactRegistry[ArrayCollection]]:
        return RegressionArrayCollectionRegistry

    @classmethod
    def _get_plot_collection_registry(
        cls,
    ) -> type[RegressionArtifactRegistry[PlotCollection]]:
        return RegressionPlotCollectionRegistry
