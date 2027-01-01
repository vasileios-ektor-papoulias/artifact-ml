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
from artifact_core._domains.classification.engine import ClassificationEngine
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core._utils.collections.entity_store import IdentifierType
from artifact_core.binary_classification._registries.array_collections import (
    BinaryClassificationArrayCollectionRegistry,
)
from artifact_core.binary_classification._registries.arrays import BinaryClassificationArrayRegistry
from artifact_core.binary_classification._registries.base import (
    BinaryClassificationArtifactRegistry,
)
from artifact_core.binary_classification._registries.plot_collections import (
    BinaryClassificationPlotCollectionRegistry,
)
from artifact_core.binary_classification._registries.plots import BinaryClassificationPlotRegistry
from artifact_core.binary_classification._registries.score_collections import (
    BinaryClassificationScoreCollectionRegistry,
)
from artifact_core.binary_classification._registries.scores import BinaryClassificationScoreRegistry
from artifact_core.binary_classification._resources import (
    BinaryClassificationArtifactResources,
    BinaryClassificationArtifactResourcesBase,
)

IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class BinaryClassificationEngine(
    ClassificationEngine[BinaryClassStore, BinaryClassificationResults, BinaryClassSpecProtocol]
):
    def produce_binary_classification_score(
        self,
        score_type: ArtifactType[
            BinaryClassificationArtifactResourcesBase, Score, ArtifactHyperparamsT
        ],
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs_pos: Mapping[IdentifierT, float] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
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

    def produce_binary_classification_array(
        self,
        array_type: ArtifactType[
            BinaryClassificationArtifactResourcesBase, Array, ArtifactHyperparamsT
        ],
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs_pos: Mapping[IdentifierT, float] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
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

    def produce_binary_classification_plot(
        self,
        plot_type: ArtifactType[
            BinaryClassificationArtifactResourcesBase, Plot, ArtifactHyperparamsT
        ],
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs_pos: Mapping[IdentifierT, float] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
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

    def produce_binary_classification_score_collection(
        self,
        score_collection_type: ArtifactType[
            BinaryClassificationArtifactResourcesBase, ScoreCollection, ArtifactHyperparamsT
        ],
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs_pos: Mapping[IdentifierT, float] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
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

    def produce_binary_classification_array_collection(
        self,
        array_collection_type: ArtifactType[
            BinaryClassificationArtifactResourcesBase, ArrayCollection, ArtifactHyperparamsT
        ],
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs_pos: Mapping[IdentifierT, float] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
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

    def produce_binary_classification_plot_collection(
        self,
        plot_collection_type: ArtifactType[
            BinaryClassificationArtifactResourcesBase, PlotCollection, ArtifactHyperparamsT
        ],
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs_pos: Mapping[IdentifierT, float] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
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

    @classmethod
    def _get_score_registry(cls) -> type[BinaryClassificationArtifactRegistry[Score]]:
        return BinaryClassificationScoreRegistry

    @classmethod
    def _get_array_registry(cls) -> type[BinaryClassificationArtifactRegistry[Array]]:
        return BinaryClassificationArrayRegistry

    @classmethod
    def _get_plot_registry(cls) -> type[BinaryClassificationArtifactRegistry[Plot]]:
        return BinaryClassificationPlotRegistry

    @classmethod
    def _get_score_collection_registry(
        cls,
    ) -> type[BinaryClassificationArtifactRegistry[ScoreCollection]]:
        return BinaryClassificationScoreCollectionRegistry

    @classmethod
    def _get_array_collection_registry(
        cls,
    ) -> type[BinaryClassificationArtifactRegistry[ArrayCollection]]:
        return BinaryClassificationArrayCollectionRegistry

    @classmethod
    def _get_plot_collection_registry(
        cls,
    ) -> type[BinaryClassificationArtifactRegistry[PlotCollection]]:
        return BinaryClassificationPlotCollectionRegistry
