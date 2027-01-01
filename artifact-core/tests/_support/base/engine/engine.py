from artifact_core._base.orchestration.engine import ArtifactEngine

from tests._support.base.registries.array_collections import DummyArrayCollectionRegistry
from tests._support.base.registries.arrays import DummyArrayRegistry
from tests._support.base.registries.plot_collections import DummyPlotCollectionRegistry
from tests._support.base.registries.plots import DummyPlotRegistry
from tests._support.base.registries.score_collections import DummyScoreCollectionRegistry
from tests._support.base.registries.scores import DummyScoreRegistry
from tests._support.base.resource_spec import DummyResourceSpec
from tests._support.base.resources import DummyArtifactResources


class DummyArtifactEngine(ArtifactEngine[DummyArtifactResources, DummyResourceSpec]):
    @classmethod
    def _get_score_registry(cls) -> type[DummyScoreRegistry]:
        return DummyScoreRegistry

    @classmethod
    def _get_array_registry(cls) -> type[DummyArrayRegistry]:
        return DummyArrayRegistry

    @classmethod
    def _get_plot_registry(cls) -> type[DummyPlotRegistry]:
        return DummyPlotRegistry

    @classmethod
    def _get_score_collection_registry(cls) -> type[DummyScoreCollectionRegistry]:
        return DummyScoreCollectionRegistry

    @classmethod
    def _get_array_collection_registry(cls) -> type[DummyArrayCollectionRegistry]:
        return DummyArrayCollectionRegistry

    @classmethod
    def _get_plot_collection_registry(cls) -> type[DummyPlotCollectionRegistry]:
        return DummyPlotCollectionRegistry
