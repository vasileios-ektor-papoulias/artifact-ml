from tests._support.dummy.plans.base import DummyPlanBase
from tests._support.dummy.types.array_collections import (
    DummyArrayCollections,
    DummyArrayCollectionType,
)
from tests._support.dummy.types.arrays import DummyArrays, DummyArrayType
from tests._support.dummy.types.plot_collections import (
    DummyPlotCollections,
    DummyPlotCollectionType,
)
from tests._support.dummy.types.plots import DummyPlots, DummyPlotType
from tests._support.dummy.types.score_collections import (
    DummyScoreCollections,
    DummyScoreCollectionType,
)
from tests._support.dummy.types.scores import DummyScores, DummyScoreType


class AllModalitiesPlan(DummyPlanBase):
    @staticmethod
    def _get_score_types() -> list[DummyScoreType]:
        return [DummyScores.OFFSET_SCORE]

    @staticmethod
    def _get_array_types() -> list[DummyArrayType]:
        return [DummyArrays.FIRST_ARRAY]

    @staticmethod
    def _get_plot_types() -> list[DummyPlotType]:
        return [DummyPlots.FIRST_PLOT]

    @staticmethod
    def _get_score_collection_types() -> list[DummyScoreCollectionType]:
        return [DummyScoreCollections.FIRST_SCORE_COLLECTION]

    @staticmethod
    def _get_array_collection_types() -> list[DummyArrayCollectionType]:
        return [DummyArrayCollections.FIRST_ARRAY_COLLECTION]

    @staticmethod
    def _get_plot_collection_types() -> list[DummyPlotCollectionType]:
        return [DummyPlotCollections.FIRST_PLOT_COLLECTION]
