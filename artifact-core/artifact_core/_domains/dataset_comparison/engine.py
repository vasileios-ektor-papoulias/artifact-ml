from typing import Any, Generic, Mapping, Optional, TypeVar, Union, overload

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.core.resource_spec import ResourceSpecProtocol
from artifact_core._base.orchestration.engine import ArtifactEngine
from artifact_core._base.primitives.artifact_key import ArtifactKey
from artifact_core._base.primitives.artifact_type import ArtifactType, KeyedArtifactType
from artifact_core._base.typing.artifact_result import (
    Array,
    ArrayCollection,
    Plot,
    PlotCollection,
    Score,
    ScoreCollection,
)
from artifact_core._domains.dataset_comparison.artifact import DatasetComparisonArtifactResources

DatasetT = TypeVar("DatasetT")
ResourceSpecProtocolT = TypeVar("ResourceSpecProtocolT", bound=ResourceSpecProtocol)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)
ScoreTypeT = TypeVar("ScoreTypeT", bound=ArtifactType)
ArrayTypeT = TypeVar("ArrayTypeT", bound=ArtifactType)
PlotTypeT = TypeVar("PlotTypeT", bound=ArtifactType)
ScoreCollectionTypeT = TypeVar("ScoreCollectionTypeT", bound=ArtifactType)
ArrayCollectionTypeT = TypeVar("ArrayCollectionTypeT", bound=ArtifactType)
PlotCollectionTypeT = TypeVar("PlotCollectionTypeT", bound=ArtifactType)


class DatasetComparisonEngine(
    ArtifactEngine[
        DatasetComparisonArtifactResources[DatasetT],
        ResourceSpecProtocolT,
        ScoreTypeT,
        ArrayTypeT,
        PlotTypeT,
        ScoreCollectionTypeT,
        ArrayCollectionTypeT,
        PlotCollectionTypeT,
    ],
    Generic[
        DatasetT,
        ResourceSpecProtocolT,
        ScoreTypeT,
        ArrayTypeT,
        PlotTypeT,
        ScoreCollectionTypeT,
        ArrayCollectionTypeT,
        PlotCollectionTypeT,
    ],
):
    @overload
    def produce_dataset_comparison_score(
        self,
        score_type: KeyedArtifactType[ScoreTypeT, ArtifactKey[ArtifactHyperparamsT]],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> Score: ...

    @overload
    def produce_dataset_comparison_score(
        self,
        score_type: str,
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Score: ...

    @overload
    def produce_dataset_comparison_score(
        self,
        score_type: Union[ScoreTypeT, str],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: None = None,
    ) -> Score: ...

    def produce_dataset_comparison_score(
        self,
        score_type: Any,
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Score:
        resources = DatasetComparisonArtifactResources[DatasetT](
            dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
        )
        return super().produce_score(
            score_type=score_type, resources=resources, hyperparams=hyperparams
        )

    @overload
    def produce_dataset_comparison_array(
        self,
        array_type: KeyedArtifactType[ArrayTypeT, ArtifactKey[ArtifactHyperparamsT]],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> Array: ...

    @overload
    def produce_dataset_comparison_array(
        self,
        array_type: str,
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Array: ...

    @overload
    def produce_dataset_comparison_array(
        self,
        array_type: Union[ArrayTypeT, str],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: None = None,
    ) -> Array: ...

    def produce_dataset_comparison_array(
        self,
        array_type: Any,
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Array:
        resources = DatasetComparisonArtifactResources[DatasetT](
            dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
        )
        return super().produce_array(
            array_type=array_type, resources=resources, hyperparams=hyperparams
        )

    @overload
    def produce_dataset_comparison_plot(
        self,
        plot_type: KeyedArtifactType[PlotTypeT, ArtifactKey[ArtifactHyperparamsT]],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> Plot: ...

    @overload
    def produce_dataset_comparison_plot(
        self,
        plot_type: str,
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Plot: ...

    @overload
    def produce_dataset_comparison_plot(
        self,
        plot_type: Union[PlotTypeT, str],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: None = None,
    ) -> Plot: ...

    def produce_dataset_comparison_plot(
        self,
        plot_type: Any,
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Plot:
        resources = DatasetComparisonArtifactResources[DatasetT](
            dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
        )
        return super().produce_plot(
            plot_type=plot_type, resources=resources, hyperparams=hyperparams
        )

    @overload
    def produce_dataset_comparison_score_collection(
        self,
        score_collection_type: KeyedArtifactType[
            ScoreCollectionTypeT, ArtifactKey[ArtifactHyperparamsT]
        ],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> ScoreCollection: ...

    @overload
    def produce_dataset_comparison_score_collection(
        self,
        score_collection_type: str,
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> ScoreCollection: ...

    @overload
    def produce_dataset_comparison_score_collection(
        self,
        score_collection_type: Union[ScoreCollectionTypeT, str],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: None = None,
    ) -> ScoreCollection: ...

    def produce_dataset_comparison_score_collection(
        self,
        score_collection_type: Any,
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> ScoreCollection:
        resources = DatasetComparisonArtifactResources[DatasetT](
            dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
        )
        return super().produce_score_collection(
            score_collection_type=score_collection_type,
            resources=resources,
            hyperparams=hyperparams,
        )

    @overload
    def produce_dataset_comparison_array_collection(
        self,
        array_collection_type: KeyedArtifactType[
            ArrayCollectionTypeT, ArtifactKey[ArtifactHyperparamsT]
        ],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> ArrayCollection: ...

    @overload
    def produce_dataset_comparison_array_collection(
        self,
        array_collection_type: str,
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> ArrayCollection: ...

    @overload
    def produce_dataset_comparison_array_collection(
        self,
        array_collection_type: Union[ArrayCollectionTypeT, str],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: None = None,
    ) -> ArrayCollection: ...

    def produce_dataset_comparison_array_collection(
        self,
        array_collection_type: Any,
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> ArrayCollection:
        resources = DatasetComparisonArtifactResources[DatasetT](
            dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
        )
        return super().produce_array_collection(
            array_collection_type=array_collection_type,
            resources=resources,
            hyperparams=hyperparams,
        )

    @overload
    def produce_dataset_comparison_plot_collection(
        self,
        plot_collection_type: KeyedArtifactType[
            PlotCollectionTypeT, ArtifactKey[ArtifactHyperparamsT]
        ],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> PlotCollection: ...

    @overload
    def produce_dataset_comparison_plot_collection(
        self,
        plot_collection_type: str,
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> PlotCollection: ...

    @overload
    def produce_dataset_comparison_plot_collection(
        self,
        plot_collection_type: Union[PlotCollectionTypeT, str],
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: None = None,
    ) -> PlotCollection: ...

    def produce_dataset_comparison_plot_collection(
        self,
        plot_collection_type: Any,
        dataset_real: DatasetT,
        dataset_synthetic: DatasetT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> PlotCollection:
        resources = DatasetComparisonArtifactResources[DatasetT](
            dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
        )
        return super().produce_plot_collection(
            plot_collection_type=plot_collection_type, resources=resources, hyperparams=hyperparams
        )
