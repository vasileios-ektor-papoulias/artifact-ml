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
from artifact_core._domains.classification.resources import ClassificationArtifactResources
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resources.classification.class_store import ClassStore
from artifact_core._libs.resources.classification.classification_results import (
    ClassificationResults,
)

ClassSpecProtocolT = TypeVar("ClassSpecProtocolT", bound=ClassSpecProtocol)
ClassStoreT = TypeVar("ClassStoreT", bound=ClassStore[ClassSpecProtocol])
ClassificationResultsT = TypeVar(
    "ClassificationResultsT", bound=ClassificationResults[ClassSpecProtocol]
)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class ClassificationEngine(
    ArtifactEngine[
        ClassificationArtifactResources[ClassStoreT, ClassificationResultsT],
        ClassSpecProtocolT,
    ],
    Generic[
        ClassStoreT,
        ClassificationResultsT,
        ClassSpecProtocolT,
    ],
):
    def produce_classification_score(
        self,
        score_type: ArtifactType[
            ClassificationArtifactResources[ClassStoreT, ClassificationResultsT],
            Score,
            ArtifactHyperparamsT,
        ],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Score:
        resources = ClassificationArtifactResources[ClassStoreT, ClassificationResultsT](
            true_class_store=true_class_store, classification_results=classification_results
        )
        return super().produce_score(
            score_type=score_type, resources=resources, hyperparams=hyperparams
        )

    def produce_classification_array(
        self,
        array_type: ArtifactType[
            ClassificationArtifactResources[ClassStoreT, ClassificationResultsT],
            Array,
            ArtifactHyperparamsT,
        ],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Array:
        resources = ClassificationArtifactResources[ClassStoreT, ClassificationResultsT](
            true_class_store=true_class_store, classification_results=classification_results
        )
        return super().produce_array(
            array_type=array_type, resources=resources, hyperparams=hyperparams
        )

    def produce_classification_plot(
        self,
        plot_type: ArtifactType[
            ClassificationArtifactResources[ClassStoreT, ClassificationResultsT],
            Plot,
            ArtifactHyperparamsT,
        ],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Plot:
        resources = ClassificationArtifactResources[ClassStoreT, ClassificationResultsT](
            true_class_store=true_class_store, classification_results=classification_results
        )
        return super().produce_plot(
            plot_type=plot_type, resources=resources, hyperparams=hyperparams
        )

    def produce_classification_score_collection(
        self,
        score_collection_type: ArtifactType[
            ClassificationArtifactResources[ClassStoreT, ClassificationResultsT],
            ScoreCollection,
            ArtifactHyperparamsT,
        ],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ScoreCollection:
        resources = ClassificationArtifactResources[ClassStoreT, ClassificationResultsT](
            true_class_store=true_class_store, classification_results=classification_results
        )
        return super().produce_score_collection(
            score_collection_type=score_collection_type,
            resources=resources,
            hyperparams=hyperparams,
        )

    def produce_classification_array_collection(
        self,
        array_collection_type: ArtifactType[
            ClassificationArtifactResources[ClassStoreT, ClassificationResultsT],
            ArrayCollection,
            ArtifactHyperparamsT,
        ],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ArrayCollection:
        resources = ClassificationArtifactResources[ClassStoreT, ClassificationResultsT](
            true_class_store=true_class_store, classification_results=classification_results
        )
        return super().produce_array_collection(
            array_collection_type=array_collection_type,
            resources=resources,
            hyperparams=hyperparams,
        )

    def produce_classification_plot_collection(
        self,
        plot_collection_type: ArtifactType[
            ClassificationArtifactResources[ClassStoreT, ClassificationResultsT],
            PlotCollection,
            ArtifactHyperparamsT,
        ],
        true_class_store: ClassStoreT,
        classification_results: ClassificationResultsT,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> PlotCollection:
        resources = ClassificationArtifactResources[ClassStoreT, ClassificationResultsT](
            true_class_store=true_class_store, classification_results=classification_results
        )
        return super().produce_plot_collection(
            plot_collection_type=plot_collection_type, resources=resources, hyperparams=hyperparams
        )
