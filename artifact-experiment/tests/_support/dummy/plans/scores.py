from tests._support.dummy.plans.base import DummyPlanBase
from tests._support.dummy.types.array_collections import DummyArrayCollectionType
from tests._support.dummy.types.arrays import DummyArrayType
from tests._support.dummy.types.plot_collections import DummyPlotCollectionType
from tests._support.dummy.types.plots import DummyPlotType
from tests._support.dummy.types.score_collections import DummyScoreCollectionType
from tests._support.dummy.types.scores import CustomScores, DummyScores, DummyScoreType


class ScoresPlan(DummyPlanBase):
    @staticmethod
    def _get_score_types() -> list[DummyScoreType]:
        return [DummyScores.OFFSET_SCORE, DummyScores.POWER_SCORE, CustomScores.CUSTOM_SCORE]

    @staticmethod
    def _get_array_types() -> list[DummyArrayType]:
        return []

    @staticmethod
    def _get_plot_types() -> list[DummyPlotType]:
        return []

    @staticmethod
    def _get_score_collection_types() -> list[DummyScoreCollectionType]:
        return []

    @staticmethod
    def _get_array_collection_types() -> list[DummyArrayCollectionType]:
        return []

    @staticmethod
    def _get_plot_collection_types() -> list[DummyPlotCollectionType]:
        return []
