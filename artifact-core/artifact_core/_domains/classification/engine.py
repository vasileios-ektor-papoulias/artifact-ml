from typing import Any, Generic, Mapping, Optional, TypeVar, Union, overload

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.orchestration.engine import ArtifactEngine
from artifact_core._base.orchestration.registry import ArtifactType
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
from artifact_core._domains.classification.artifact import ClassificationArtifactResources
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resources.classification.class_store import ClassStore
from artifact_core._libs.resources.classification.classification_results import (
    ClassificationResults,
)

ClassSpecProtocolT = TypeVar("ClassSpecProtocolT", bound=ClassSpecProtocol)
ClassStoreT = TypeVar("ClassStoreT", bound=ClassStore)
ClassificationResultsT = TypeVar("ClassificationResultsT", bound=ClassificationResults)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)
ScoreTypeT = TypeVar("ScoreTypeT", bound=ArtifactType)
ArrayTypeT = TypeVar("ArrayTypeT", bound=ArtifactType)
PlotTypeT = TypeVar("PlotTypeT", bound=ArtifactType)
ScoreCollectionTypeT = TypeVar("ScoreCollectionTypeT", bound=ArtifactType)
ArrayCollectionTypeT = TypeVar("ArrayCollectionTypeT", bound=ArtifactType)
PlotCollectionTypeT = TypeVar("PlotCollectionTypeT", bound=ArtifactType)


class ClassificationEngine(
    ArtifactEngine[
        ClassificationArtifactResources[ClassStoreT, ClassificationResultsT],
        ClassSpecProtocolT,
        ScoreTypeT,
        ArrayTypeT,
        PlotTypeT,
        ScoreCollectionTypeT,
        ArrayCollectionTypeT,
        PlotCollectionTypeT,
    ],
    Generic[
        ClassStoreT,
        ClassificationResultsT,
        ClassSpecProtocolT,
        ScoreTypeT,
        ArrayTypeT,
        PlotTypeT,
        ScoreCollectionTypeT,
        ArrayCollectionTypeT,
        PlotCollectionTypeT,
    ],
):
    @overload
    def produce_classification_score(
        self,
        score_type: KeyedArtifactType[ScoreTypeT, ArtifactKey[ArtifactHyperparamsT]],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> Score: ...

    @overload
    def produce_classification_score(
        self,
        score_type: str,
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Score: ...

    @overload
    def produce_classification_score(
        self,
        score_type: Union[ScoreTypeT, str],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: None = None,
    ) -> Score: ...

    def produce_classification_score(
        self,
        score_type: Any,
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Score:
        resources = ClassificationArtifactResources(
            true_class_store=true_class_store, classification_results=classification_results
        )
        return super().produce_score(
            score_type=score_type, resources=resources, hyperparams=hyperparams
        )

    @overload
    def produce_classification_array(
        self,
        array_type: KeyedArtifactType[ArrayTypeT, ArtifactKey[ArtifactHyperparamsT]],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> Array: ...

    @overload
    def produce_classification_array(
        self,
        array_type: str,
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Array: ...

    @overload
    def produce_classification_array(
        self,
        array_type: Union[ArrayTypeT, str],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: None = None,
    ) -> Array: ...

    def produce_classification_array(
        self,
        array_type: Any,
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Array:
        resources = ClassificationArtifactResources(
            true_class_store=true_class_store, classification_results=classification_results
        )
        return super().produce_array(
            array_type=array_type, resources=resources, hyperparams=hyperparams
        )

    @overload
    def produce_classification_plot(
        self,
        plot_type: KeyedArtifactType[PlotTypeT, ArtifactKey[ArtifactHyperparamsT]],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> Plot: ...

    @overload
    def produce_classification_plot(
        self,
        plot_type: str,
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Plot: ...

    @overload
    def produce_classification_plot(
        self,
        plot_type: Union[PlotTypeT, str],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: None = None,
    ) -> Plot: ...

    def produce_classification_plot(
        self,
        plot_type: Any,
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Plot:
        resources = ClassificationArtifactResources(
            true_class_store=true_class_store, classification_results=classification_results
        )
        return super().produce_plot(
            plot_type=plot_type, resources=resources, hyperparams=hyperparams
        )

    @overload
    def produce_classification_score_collection(
        self,
        score_collection_type: KeyedArtifactType[
            ScoreCollectionTypeT, ArtifactKey[ArtifactHyperparamsT]
        ],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> ScoreCollection: ...

    @overload
    def produce_classification_score_collection(
        self,
        score_collection_type: str,
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> ScoreCollection: ...

    @overload
    def produce_classification_score_collection(
        self,
        score_collection_type: Union[ScoreCollectionTypeT, str],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: None = None,
    ) -> ScoreCollection: ...

    def produce_classification_score_collection(
        self,
        score_collection_type: Any,
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> ScoreCollection:
        resources = ClassificationArtifactResources(
            true_class_store=true_class_store, classification_results=classification_results
        )
        return super().produce_score_collection(
            score_collection_type=score_collection_type,
            resources=resources,
            hyperparams=hyperparams,
        )

    @overload
    def produce_classification_array_collection(
        self,
        array_collection_type: KeyedArtifactType[
            ArrayCollectionTypeT, ArtifactKey[ArtifactHyperparamsT]
        ],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> ArrayCollection: ...

    @overload
    def produce_classification_array_collection(
        self,
        array_collection_type: str,
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> ArrayCollection: ...

    @overload
    def produce_classification_array_collection(
        self,
        array_collection_type: Union[ArrayCollectionTypeT, str],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: None = None,
    ) -> ArrayCollection: ...

    def produce_classification_array_collection(
        self,
        array_collection_type: Any,
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> ArrayCollection:
        resources = ClassificationArtifactResources(
            true_class_store=true_class_store, classification_results=classification_results
        )
        return super().produce_array_collection(
            array_collection_type=array_collection_type,
            resources=resources,
            hyperparams=hyperparams,
        )

    @overload
    def produce_classification_plot_collection(
        self,
        plot_collection_type: KeyedArtifactType[
            PlotCollectionTypeT, ArtifactKey[ArtifactHyperparamsT]
        ],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> PlotCollection: ...

    @overload
    def produce_classification_plot_collection(
        self,
        plot_collection_type: str,
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> PlotCollection: ...

    @overload
    def produce_classification_plot_collection(
        self,
        plot_collection_type: Union[PlotCollectionTypeT, str],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: None = None,
    ) -> PlotCollection: ...

    def produce_classification_plot_collection(
        self,
        plot_collection_type: Any,
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> PlotCollection:
        resources = ClassificationArtifactResources(
            true_class_store=true_class_store, classification_results=classification_results
        )
        return super().produce_plot_collection(
            plot_collection_type=plot_collection_type, resources=resources, hyperparams=hyperparams
        )
