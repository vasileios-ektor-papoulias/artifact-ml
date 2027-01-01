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
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resources.classification.distribution_store import ClassDistribution
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core._utils.collections.entity_store import IdentifierType
from artifact_core.multiclass_classification._registries.array_collections import (
    MulticlassClassificationArrayCollectionRegistry,
)
from artifact_core.multiclass_classification._registries.arrays import (
    MulticlassClassificationArrayRegistry,
)
from artifact_core.multiclass_classification._registries.base import (
    MulticlassClassificationArtifactRegistry,
)
from artifact_core.multiclass_classification._registries.plot_collections import (
    MulticlassClassificationPlotCollectionRegistry,
)
from artifact_core.multiclass_classification._registries.plots import (
    MulticlassClassificationPlotRegistry,
)
from artifact_core.multiclass_classification._registries.score_collections import (
    MulticlassClassificationScoreCollectionRegistry,
)
from artifact_core.multiclass_classification._registries.scores import (
    MulticlassClassificationScoreRegistry,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
    MulticlassClassificationArtifactResourcesBase,
)

IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class MulticlassClassificationEngine(
    ClassificationEngine[MulticlassClassStore, MulticlassClassificationResults, ClassSpecProtocol]
):
    def produce_multiclass_classification_score(
        self,
        score_type: ArtifactType[
            MulticlassClassificationArtifactResourcesBase, Score, ArtifactHyperparamsT
        ],
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs: Mapping[IdentifierT, ClassDistribution] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Score:
        resources = MulticlassClassificationArtifactResources.from_spec(
            class_spec=self._resource_spec,
            true=true,
            predicted=predicted,
            probs=probs,
        )
        return super().produce_score(
            score_type=score_type, resources=resources, hyperparams=hyperparams
        )

    def produce_multiclass_classification_array(
        self,
        array_type: ArtifactType[
            MulticlassClassificationArtifactResourcesBase, Array, ArtifactHyperparamsT
        ],
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs: Mapping[IdentifierT, ClassDistribution] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Array:
        resources = MulticlassClassificationArtifactResources.from_spec(
            class_spec=self._resource_spec,
            true=true,
            predicted=predicted,
            probs=probs,
        )
        return super().produce_array(
            array_type=array_type, resources=resources, hyperparams=hyperparams
        )

    def produce_multiclass_classification_plot(
        self,
        plot_type: ArtifactType[
            MulticlassClassificationArtifactResourcesBase, Plot, ArtifactHyperparamsT
        ],
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs: Mapping[IdentifierT, ClassDistribution] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> Plot:
        resources = MulticlassClassificationArtifactResources.from_spec(
            class_spec=self._resource_spec,
            true=true,
            predicted=predicted,
            probs=probs,
        )
        return super().produce_plot(
            plot_type=plot_type, resources=resources, hyperparams=hyperparams
        )

    def produce_multiclass_classification_score_collection(
        self,
        score_collection_type: ArtifactType[
            MulticlassClassificationArtifactResourcesBase, ScoreCollection, ArtifactHyperparamsT
        ],
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs: Mapping[IdentifierT, ClassDistribution] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ScoreCollection:
        resources = MulticlassClassificationArtifactResources.from_spec(
            class_spec=self._resource_spec,
            true=true,
            predicted=predicted,
            probs=probs,
        )
        return super().produce_score_collection(
            score_collection_type=score_collection_type,
            resources=resources,
            hyperparams=hyperparams,
        )

    def produce_multiclass_classification_array_collection(
        self,
        array_collection_type: ArtifactType[
            MulticlassClassificationArtifactResourcesBase, ArrayCollection, ArtifactHyperparamsT
        ],
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs: Mapping[IdentifierT, ClassDistribution] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> ArrayCollection:
        resources = MulticlassClassificationArtifactResources.from_spec(
            class_spec=self._resource_spec,
            true=true,
            predicted=predicted,
            probs=probs,
        )
        return super().produce_array_collection(
            array_collection_type=array_collection_type,
            resources=resources,
            hyperparams=hyperparams,
        )

    def produce_multiclass_classification_plot_collection(
        self,
        plot_collection_type: ArtifactType[
            MulticlassClassificationArtifactResourcesBase, PlotCollection, ArtifactHyperparamsT
        ],
        true: Mapping[IdentifierT, str],
        predicted: Mapping[IdentifierT, str],
        probs: Mapping[IdentifierT, ClassDistribution] | None = None,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> PlotCollection:
        resources = MulticlassClassificationArtifactResources.from_spec(
            class_spec=self._resource_spec,
            true=true,
            predicted=predicted,
            probs=probs,
        )
        return super().produce_plot_collection(
            plot_collection_type=plot_collection_type, resources=resources, hyperparams=hyperparams
        )

    @classmethod
    def _get_score_registry(cls) -> type[MulticlassClassificationArtifactRegistry[Score]]:
        return MulticlassClassificationScoreRegistry

    @classmethod
    def _get_array_registry(cls) -> type[MulticlassClassificationArtifactRegistry[Array]]:
        return MulticlassClassificationArrayRegistry

    @classmethod
    def _get_plot_registry(cls) -> type[MulticlassClassificationArtifactRegistry[Plot]]:
        return MulticlassClassificationPlotRegistry

    @classmethod
    def _get_score_collection_registry(
        cls,
    ) -> type[MulticlassClassificationArtifactRegistry[ScoreCollection]]:
        return MulticlassClassificationScoreCollectionRegistry

    @classmethod
    def _get_array_collection_registry(
        cls,
    ) -> type[MulticlassClassificationArtifactRegistry[ArrayCollection]]:
        return MulticlassClassificationArrayCollectionRegistry

    @classmethod
    def _get_plot_collection_registry(
        cls,
    ) -> type[MulticlassClassificationArtifactRegistry[PlotCollection]]:
        return MulticlassClassificationPlotCollectionRegistry
