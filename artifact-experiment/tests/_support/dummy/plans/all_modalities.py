from tests._support.dummy.plans.base import DummyPlanBase
from tests._support.dummy.types.array_collections import DummyArrayCollectionType
from tests._support.dummy.types.arrays import DummyArrayType
from tests._support.dummy.types.plot_collections import DummyPlotCollectionType
from tests._support.dummy.types.plots import DummyPlotType
from tests._support.dummy.types.score_collections import DummyScoreCollectionType
from tests._support.dummy.types.scores import DummyScoreType


class AllModalitiesPlan(DummyPlanBase):
    @staticmethod
    def _get_score_types() -> list[DummyScoreType]:
        return [DummyScoreType.OFFSET_SCORE]

    @staticmethod
    def _get_array_types() -> list[DummyArrayType]:
        return [DummyArrayType.FIRST_ARRAY]

    @staticmethod
    def _get_plot_types() -> list[DummyPlotType]:
        return [DummyPlotType.FIRST_PLOT]

    @staticmethod
    def _get_score_collection_types() -> list[DummyScoreCollectionType]:
        return [DummyScoreCollectionType.FIRST_SCORE_COLLECTION]

    @staticmethod
    def _get_array_collection_types() -> list[DummyArrayCollectionType]:
        return [DummyArrayCollectionType.FIRST_ARRAY_COLLECTION]

    @staticmethod
    def _get_plot_collection_types() -> list[DummyPlotCollectionType]:
        return [DummyPlotCollectionType.FIRST_PLOT_COLLECTION]

    @staticmethod
    def _get_custom_score_types() -> list[str]:
        return ["CUSTOM_SCORE"]

    @staticmethod
    def _get_custom_array_types() -> list[str]:
        return ["CUSTOM_ARRAY"]

    @staticmethod
    def _get_custom_plot_types() -> list[str]:
        return ["CUSTOM_PLOT"]

    @staticmethod
    def _get_custom_score_collection_types() -> list[str]:
        return ["CUSTOM_SCORE_COLLECTION"]

    @staticmethod
    def _get_custom_array_collection_types() -> list[str]:
        return ["CUSTOM_ARRAY_COLLECTION"]

    @staticmethod
    def _get_custom_plot_collection_types() -> list[str]:
        return ["CUSTOM_PLOT_COLLECTION"]
