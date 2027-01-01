from typing import Type

from artifact_experiment._base.components.factories.artifact import ArtifactCallbackFactory

from tests._base.dummy.registries.array_collections import DummyArrayCollectionRegistry
from tests._base.dummy.registries.arrays import DummyArrayRegistry
from tests._base.dummy.registries.plot_collections import DummyPlotCollectionRegistry
from tests._base.dummy.registries.plots import DummyPlotRegistry
from tests._base.dummy.registries.score_collections import DummyScoreCollectionRegistry
from tests._base.dummy.registries.scores import DummyScoreRegistry
from tests._base.dummy.resource_spec import DummyResourceSpec
from tests._base.dummy.resources import DummyArtifactResources
from tests._base.dummy.types.array_collections import DummyArrayCollectionType
from tests._base.dummy.types.arrays import DummyArrayType
from tests._base.dummy.types.plot_collections import DummyPlotCollectionType
from tests._base.dummy.types.plots import DummyPlotType
from tests._base.dummy.types.score_collections import DummyScoreCollectionType
from tests._base.dummy.types.scores import DummyScoreType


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
    def _get_score_registry() -> Type[DummyScoreRegistry]:
        return DummyScoreRegistry

    @staticmethod
    def _get_array_registry() -> Type[DummyArrayRegistry]:
        return DummyArrayRegistry

    @staticmethod
    def _get_plot_registry() -> Type[DummyPlotRegistry]:
        return DummyPlotRegistry

    @staticmethod
    def _get_score_collection_registry() -> Type[DummyScoreCollectionRegistry]:
        return DummyScoreCollectionRegistry

    @staticmethod
    def _get_array_collection_registry() -> Type[DummyArrayCollectionRegistry]:
        return DummyArrayCollectionRegistry

    @staticmethod
    def _get_plot_collection_registry() -> Type[DummyPlotCollectionRegistry]:
        return DummyPlotCollectionRegistry
