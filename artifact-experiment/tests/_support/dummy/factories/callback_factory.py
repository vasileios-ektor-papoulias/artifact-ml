from artifact_experiment._base.components.factories.artifact import ArtifactCallbackFactory

from tests._support.dummy.registries.array_collections import DummyArrayCollectionRegistry
from tests._support.dummy.registries.arrays import DummyArrayRegistry
from tests._support.dummy.registries.plot_collections import DummyPlotCollectionRegistry
from tests._support.dummy.registries.plots import DummyPlotRegistry
from tests._support.dummy.registries.score_collections import DummyScoreCollectionRegistry
from tests._support.dummy.registries.scores import DummyScoreRegistry
from tests._support.dummy.resource_spec import DummyResourceSpec
from tests._support.dummy.resources import DummyArtifactResources
from tests._support.dummy.types.array_collections import DummyArrayCollectionType
from tests._support.dummy.types.arrays import DummyArrayType
from tests._support.dummy.types.plot_collections import DummyPlotCollectionType
from tests._support.dummy.types.plots import DummyPlotType
from tests._support.dummy.types.score_collections import DummyScoreCollectionType
from tests._support.dummy.types.scores import DummyScoreType


class DummyCallbackFactory(
    ArtifactCallbackFactory[
        DummyArtifactResources,
        DummyResourceSpec,
        DummyScoreType,
        DummyArrayType,
        DummyPlotType,
        DummyScoreCollectionType,
        DummyArrayCollectionType,
        DummyPlotCollectionType,
    ]
):
    @staticmethod
    def _get_score_registry() -> type[DummyScoreRegistry]:
        return DummyScoreRegistry

    @staticmethod
    def _get_array_registry() -> type[DummyArrayRegistry]:
        return DummyArrayRegistry

    @staticmethod
    def _get_plot_registry() -> type[DummyPlotRegistry]:
        return DummyPlotRegistry

    @staticmethod
    def _get_score_collection_registry() -> type[DummyScoreCollectionRegistry]:
        return DummyScoreCollectionRegistry

    @staticmethod
    def _get_array_collection_registry() -> type[DummyArrayCollectionRegistry]:
        return DummyArrayCollectionRegistry

    @staticmethod
    def _get_plot_collection_registry() -> type[DummyPlotCollectionRegistry]:
        return DummyPlotCollectionRegistry
