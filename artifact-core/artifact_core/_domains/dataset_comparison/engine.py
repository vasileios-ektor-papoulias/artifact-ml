from typing import Generic, TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.core.resource_spec import ResourceSpecProtocol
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
from artifact_core._domains.dataset_comparison.resources import DatasetComparisonArtifactResources

DatasetT = TypeVar("DatasetT")
ResourceSpecProtocolT = TypeVar("ResourceSpecProtocolT", bound=ResourceSpecProtocol)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DatasetComparisonEngine(
    ArtifactEngine[
        DatasetComparisonArtifactResources[DatasetT],
        ResourceSpecProtocolT,
    ],
    Generic[
        DatasetT,
        ResourceSpecProtocolT,
    ],
):
    def produce_dataset_comparison_score(
        self,
        score_type: ArtifactType[
            DatasetComparisonArtifactResources[DatasetT], Score, ArtifactHyperparamsT
        ],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Score:
        resources = DatasetComparisonArtifactResources[DatasetT](
            dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
        )
        return super().produce_score(
            score_type=score_type, resources=resources, hyperparams=hyperparams
        )

    def produce_dataset_comparison_array(
        self,
        array_type: ArtifactType[
            DatasetComparisonArtifactResources[DatasetT], Array, ArtifactHyperparamsT
        ],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Array:
        resources = DatasetComparisonArtifactResources[DatasetT](
            dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
        )
        return super().produce_array(
            array_type=array_type, resources=resources, hyperparams=hyperparams
        )

    def produce_dataset_comparison_plot(
        self,
        plot_type: ArtifactType[
            DatasetComparisonArtifactResources[DatasetT], Plot, ArtifactHyperparamsT
        ],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Plot:
        resources = DatasetComparisonArtifactResources[DatasetT](
            dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
        )
        return super().produce_plot(
            plot_type=plot_type, resources=resources, hyperparams=hyperparams
        )

    def produce_dataset_comparison_score_collection(
        self,
        score_collection_type: ArtifactType[
            DatasetComparisonArtifactResources[DatasetT], ScoreCollection, ArtifactHyperparamsT
        ],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ScoreCollection:
        resources = DatasetComparisonArtifactResources[DatasetT](
            dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
        )
        return super().produce_score_collection(
            score_collection_type=score_collection_type,
            resources=resources,
            hyperparams=hyperparams,
        )

    def produce_dataset_comparison_array_collection(
        self,
        array_collection_type: ArtifactType[
            DatasetComparisonArtifactResources[DatasetT], ArrayCollection, ArtifactHyperparamsT
        ],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ArrayCollection:
        resources = DatasetComparisonArtifactResources[DatasetT](
            dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
        )
        return super().produce_array_collection(
            array_collection_type=array_collection_type,
            resources=resources,
            hyperparams=hyperparams,
        )

    def produce_dataset_comparison_plot_collection(
        self,
        plot_collection_type: ArtifactType[
            DatasetComparisonArtifactResources[DatasetT], PlotCollection, ArtifactHyperparamsT
        ],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> PlotCollection:
        resources = DatasetComparisonArtifactResources[DatasetT](
            dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
        )
        return super().produce_plot_collection(
            plot_collection_type=plot_collection_type, resources=resources, hyperparams=hyperparams
        )
