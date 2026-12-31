from typing import Any, Generic, Mapping, Optional, TypeVar, Union, overload

from artifact_core._base.core.hyperparams import ArtifactHyperparams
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
from artifact_core._domains.classification.engine import ClassificationEngine
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core._utils.collections.entity_store import IdentifierType
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)
ScoreTypeT = TypeVar("ScoreTypeT", bound=ArtifactType)
ArrayTypeT = TypeVar("ArrayTypeT", bound=ArtifactType)
PlotTypeT = TypeVar("PlotTypeT", bound=ArtifactType)
ScoreCollectionTypeT = TypeVar("ScoreCollectionTypeT", bound=ArtifactType)
ArrayCollectionTypeT = TypeVar("ArrayCollectionTypeT", bound=ArtifactType)
PlotCollectionTypeT = TypeVar("PlotCollectionTypeT", bound=ArtifactType)


class BinaryClassificationEngineBase(
    ClassificationEngine[
        BinaryClassStore,
        BinaryClassificationResults,
        BinaryClassSpecProtocol,
        ScoreTypeT,
        ArrayTypeT,
        PlotTypeT,
        ScoreCollectionTypeT,
        ArrayCollectionTypeT,
        PlotCollectionTypeT,
    ],
    Generic[
        ScoreTypeT,
        ArrayTypeT,
        PlotTypeT,
        ScoreCollectionTypeT,
        ArrayCollectionTypeT,
        PlotCollectionTypeT,
    ],
):
    @overload
    def produce_binary_classification_score(
        self,
        score_type: KeyedArtifactType[ScoreTypeT, ArtifactKey[ArtifactHyperparamsT]],
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> Score: ...

    @overload
    def produce_binary_classification_score(
        self,
        score_type: str,
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Score: ...

    @overload
    def produce_binary_classification_score(
        self,
        score_type: Union[ScoreTypeT, str],
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: None = None,
    ) -> Score: ...

    def produce_binary_classification_score(
        self,
        score_type: Any,
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Score:
        resources = BinaryClassificationArtifactResources.from_spec(
            class_spec=self._resource_spec,
            true=true,
            predicted=predicted,
            probs_pos=probs_pos,
        )
        return super().produce_score(
            score_type=score_type, resources=resources, hyperparams=hyperparams
        )

    @overload
    def produce_binary_classification_array(
        self,
        array_type: KeyedArtifactType[ArrayTypeT, ArtifactKey[ArtifactHyperparamsT]],
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> Array: ...

    @overload
    def produce_binary_classification_array(
        self,
        array_type: str,
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Array: ...

    @overload
    def produce_binary_classification_array(
        self,
        array_type: Union[ArrayTypeT, str],
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: None = None,
    ) -> Array: ...

    def produce_binary_classification_array(
        self,
        array_type: Any,
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Array:
        resources = BinaryClassificationArtifactResources.from_spec(
            class_spec=self._resource_spec,
            true=true,
            predicted=predicted,
            probs_pos=probs_pos,
        )
        return super().produce_array(
            array_type=array_type, resources=resources, hyperparams=hyperparams
        )

    @overload
    def produce_binary_classification_plot(
        self,
        plot_type: KeyedArtifactType[PlotTypeT, ArtifactKey[ArtifactHyperparamsT]],
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> Plot: ...

    @overload
    def produce_binary_classification_plot(
        self,
        plot_type: str,
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Plot: ...

    @overload
    def produce_binary_classification_plot(
        self,
        plot_type: Union[PlotTypeT, str],
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: None = None,
    ) -> Plot: ...

    def produce_binary_classification_plot(
        self,
        plot_type: Any,
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> Plot:
        resources = BinaryClassificationArtifactResources.from_spec(
            class_spec=self._resource_spec,
            true=true,
            predicted=predicted,
            probs_pos=probs_pos,
        )
        return super().produce_plot(
            plot_type=plot_type, resources=resources, hyperparams=hyperparams
        )

    @overload
    def produce_binary_classification_score_collection(
        self,
        score_collection_type: KeyedArtifactType[
            ScoreCollectionTypeT, ArtifactKey[ArtifactHyperparamsT]
        ],
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> ScoreCollection: ...

    @overload
    def produce_binary_classification_score_collection(
        self,
        score_collection_type: str,
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> ScoreCollection: ...

    @overload
    def produce_binary_classification_score_collection(
        self,
        score_collection_type: Union[ScoreCollectionTypeT, str],
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: None = None,
    ) -> ScoreCollection: ...

    def produce_binary_classification_score_collection(
        self,
        score_collection_type: Any,
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> ScoreCollection:
        resources = BinaryClassificationArtifactResources.from_spec(
            class_spec=self._resource_spec,
            true=true,
            predicted=predicted,
            probs_pos=probs_pos,
        )
        return super().produce_score_collection(
            score_collection_type=score_collection_type,
            resources=resources,
            hyperparams=hyperparams,
        )

    @overload
    def produce_binary_classification_array_collection(
        self,
        array_collection_type: KeyedArtifactType[
            ArrayCollectionTypeT, ArtifactKey[ArtifactHyperparamsT]
        ],
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> ArrayCollection: ...

    @overload
    def produce_binary_classification_array_collection(
        self,
        array_collection_type: str,
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> ArrayCollection: ...

    @overload
    def produce_binary_classification_array_collection(
        self,
        array_collection_type: Union[ArrayCollectionTypeT, str],
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: None = None,
    ) -> ArrayCollection: ...

    def produce_binary_classification_array_collection(
        self,
        array_collection_type: Any,
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> ArrayCollection:
        resources = BinaryClassificationArtifactResources.from_spec(
            class_spec=self._resource_spec,
            true=true,
            predicted=predicted,
            probs_pos=probs_pos,
        )
        return super().produce_array_collection(
            array_collection_type=array_collection_type,
            resources=resources,
            hyperparams=hyperparams,
        )

    @overload
    def produce_binary_classification_plot_collection(
        self,
        plot_collection_type: KeyedArtifactType[
            PlotCollectionTypeT, ArtifactKey[ArtifactHyperparamsT]
        ],
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: ArtifactHyperparamsT,
    ) -> PlotCollection: ...

    @overload
    def produce_binary_classification_plot_collection(
        self,
        plot_collection_type: str,
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> PlotCollection: ...

    @overload
    def produce_binary_classification_plot_collection(
        self,
        plot_collection_type: Union[PlotCollectionTypeT, str],
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: None = None,
    ) -> PlotCollection: ...

    def produce_binary_classification_plot_collection(
        self,
        plot_collection_type: Any,
        true: Mapping[IdentifierType, str],
        predicted: Mapping[IdentifierType, str],
        probs_pos: Optional[Mapping[IdentifierType, float]] = None,
        *,
        hyperparams: Optional[Union[ArtifactHyperparams, Mapping[str, Any]]] = None,
    ) -> PlotCollection:
        resources = BinaryClassificationArtifactResources.from_spec(
            class_spec=self._resource_spec,
            true=true,
            predicted=predicted,
            probs_pos=probs_pos,
        )
        return super().produce_plot_collection(
            plot_collection_type=plot_collection_type, resources=resources, hyperparams=hyperparams
        )
