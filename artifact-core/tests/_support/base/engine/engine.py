from artifact_core._base.orchestration.registry import ArtifactRegistry
from artifact_core._base.typing.artifact_result import (
    Array,
    ArrayCollection,
    Plot,
    PlotCollection,
    Score,
    ScoreCollection,
)

from tests._support.base.engine.base import DummyArtifactEngineBase
from tests._support.base.registries.array_collections import DummyArrayCollectionRegistry
from tests._support.base.registries.arrays import DummyArrayRegistry
from tests._support.base.registries.plot_collections import DummyPlotCollectionRegistry
from tests._support.base.registries.plots import DummyPlotRegistry
from tests._support.base.registries.score_collections import DummyScoreCollectionRegistry
from tests._support.base.registries.scores import DummyScoreRegistry
from tests._support.base.resource_spec import DummyResourceSpec
from tests._support.base.resources import DummyArtifactResources
from tests._support.base.types.array_collections import DummyArrayCollectionType
from tests._support.base.types.arrays import DummyArrayType
from tests._support.base.types.plot_collections import DummyPlotCollectionType
from tests._support.base.types.plots import DummyPlotType
from tests._support.base.types.score_collections import DummyScoreCollectionType
from tests._support.base.types.scores import DummyScoreType


class DummyArtifactEngine(
    DummyArtifactEngineBase[
        DummyScoreType,
        DummyArrayType,
        DummyPlotType,
        DummyScoreCollectionType,
        DummyArrayCollectionType,
        DummyPlotCollectionType,
    ]
):
    @classmethod
    def _get_score_registry(
        cls,
    ) -> type[ArtifactRegistry[DummyArtifactResources, DummyResourceSpec, DummyScoreType, Score]]:
        return DummyScoreRegistry

    @classmethod
    def _get_array_registry(
        cls,
    ) -> type[ArtifactRegistry[DummyArtifactResources, DummyResourceSpec, DummyArrayType, Array]]:
        return DummyArrayRegistry

    @classmethod
    def _get_plot_registry(
        cls,
    ) -> type[ArtifactRegistry[DummyArtifactResources, DummyResourceSpec, DummyPlotType, Plot]]:
        return DummyPlotRegistry

    @classmethod
    def _get_score_collection_registry(
        cls,
    ) -> type[
        ArtifactRegistry[
            DummyArtifactResources, DummyResourceSpec, DummyScoreCollectionType, ScoreCollection
        ]
    ]:
        return DummyScoreCollectionRegistry

    @classmethod
    def _get_array_collection_registry(
        cls,
    ) -> type[
        ArtifactRegistry[
            DummyArtifactResources, DummyResourceSpec, DummyArrayCollectionType, ArrayCollection
        ]
    ]:
        return DummyArrayCollectionRegistry

    @classmethod
    def _get_plot_collection_registry(
        cls,
    ) -> type[
        ArtifactRegistry[
            DummyArtifactResources, DummyResourceSpec, DummyPlotCollectionType, PlotCollection
        ]
    ]:
        return DummyPlotCollectionRegistry
