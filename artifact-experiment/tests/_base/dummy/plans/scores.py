from typing import List

from tests._base.dummy.plans.base import DummyPlanBase
from tests._base.dummy.types.array_collections import DummyArrayCollectionType
from tests._base.dummy.types.arrays import DummyArrayType
from tests._base.dummy.types.plot_collections import DummyPlotCollectionType
from tests._base.dummy.types.plots import DummyPlotType
from tests._base.dummy.types.score_collections import DummyScoreCollectionType
from tests._base.dummy.types.scores import DummyScoreType


class ScoresPlan(DummyPlanBase):
    @staticmethod
    def _get_score_types() -> List[DummyScoreType]:
        return [DummyScoreType.OFFSET_SCORE, DummyScoreType.POWER_SCORE]

    @staticmethod
    def _get_array_types() -> List[DummyArrayType]:
        return []

    @staticmethod
    def _get_plot_types() -> List[DummyPlotType]:
        return []

    @staticmethod
    def _get_score_collection_types() -> List[DummyScoreCollectionType]:
        return []

    @staticmethod
    def _get_array_collection_types() -> List[DummyArrayCollectionType]:
        return []

    @staticmethod
    def _get_plot_collection_types() -> List[DummyPlotCollectionType]:
        return []

    @staticmethod
    def _get_custom_score_types() -> List[str]:
        return ["CUSTOM_SCORE"]
