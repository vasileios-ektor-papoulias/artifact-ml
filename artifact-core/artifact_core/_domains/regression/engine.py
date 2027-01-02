from typing import Generic, TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.orchestration.engine import ArtifactEngine
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core._base.typing.artifact_result import (
    Array,
    ArrayCollection,
    Plot,
    PlotCollection,
    Score,
    ScoreCollection,
)
from artifact_core._domains.regression.resources import GenericRegressionArtifactResources
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core._libs.resources.regression.target_store import TargetStore

TargetSpecProtocolT = TypeVar("TargetSpecProtocolT", bound=TargetSpecProtocol)
TargetStoreT = TypeVar("TargetStoreT", bound=TargetStore)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class GenericRegressionEngine(
    ArtifactEngine[GenericRegressionArtifactResources[TargetStoreT], TargetSpecProtocolT],
    Generic[TargetStoreT, TargetSpecProtocolT],
):
    def produce_generic_regression_score(
        self,
        score_type: ArtifactType[
            GenericRegressionArtifactResources[TargetStoreT],
            Score,
            ArtifactHyperparamsT,
        ],
        true_store: TargetStoreT,
        predicted_store: TargetStoreT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Score:
        resources = GenericRegressionArtifactResources[TargetStoreT](
            true_store=true_store, predicted_store=predicted_store
        )
        return super().produce_score(
            score_type=score_type, resources=resources, hyperparams=hyperparams
        )

    def produce_generic_regression_array(
        self,
        array_type: ArtifactType[
            GenericRegressionArtifactResources[TargetStoreT],
            Array,
            ArtifactHyperparamsT,
        ],
        true_store: TargetStoreT,
        predicted_store: TargetStoreT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Array:
        resources = GenericRegressionArtifactResources[TargetStoreT](
            true_store=true_store, predicted_store=predicted_store
        )
        return super().produce_array(
            array_type=array_type, resources=resources, hyperparams=hyperparams
        )

    def produce_generic_regression_plot(
        self,
        plot_type: ArtifactType[
            GenericRegressionArtifactResources[TargetStoreT],
            Plot,
            ArtifactHyperparamsT,
        ],
        true_store: TargetStoreT,
        predicted_store: TargetStoreT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Plot:
        resources = GenericRegressionArtifactResources[TargetStoreT](
            true_store=true_store, predicted_store=predicted_store
        )
        return super().produce_plot(
            plot_type=plot_type, resources=resources, hyperparams=hyperparams
        )

    def produce_generic_regression_score_collection(
        self,
        score_collection_type: ArtifactType[
            GenericRegressionArtifactResources[TargetStoreT],
            ScoreCollection,
            ArtifactHyperparamsT,
        ],
        true_store: TargetStoreT,
        predicted_store: TargetStoreT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ScoreCollection:
        resources = GenericRegressionArtifactResources[TargetStoreT](
            true_store=true_store, predicted_store=predicted_store
        )
        return super().produce_score_collection(
            score_collection_type=score_collection_type,
            resources=resources,
            hyperparams=hyperparams,
        )

    def produce_generic_regression_array_collection(
        self,
        array_collection_type: ArtifactType[
            GenericRegressionArtifactResources[TargetStoreT],
            ArrayCollection,
            ArtifactHyperparamsT,
        ],
        true_store: TargetStoreT,
        predicted_store: TargetStoreT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ArrayCollection:
        resources = GenericRegressionArtifactResources[TargetStoreT](
            true_store=true_store, predicted_store=predicted_store
        )
        return super().produce_array_collection(
            array_collection_type=array_collection_type,
            resources=resources,
            hyperparams=hyperparams,
        )

    def produce_generic_regression_plot_collection(
        self,
        plot_collection_type: ArtifactType[
            GenericRegressionArtifactResources[TargetStoreT],
            PlotCollection,
            ArtifactHyperparamsT,
        ],
        true_store: TargetStoreT,
        predicted_store: TargetStoreT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> PlotCollection:
        resources = GenericRegressionArtifactResources[TargetStoreT](
            true_store=true_store, predicted_store=predicted_store
        )
        return super().produce_plot_collection(
            plot_collection_type=plot_collection_type, resources=resources, hyperparams=hyperparams
        )
