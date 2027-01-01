from tests._support.classification.engine.base import DummyClassificationEngineBase
from tests._support.classification.registries.array_collections import (
    DummyClassificationArrayCollectionRegistry,
)
from tests._support.classification.registries.arrays import (
    DummyClassificationArrayRegistry,
)
from tests._support.classification.registries.plot_collections import (
    DummyClassificationPlotCollectionRegistry,
)
from tests._support.classification.registries.plots import (
    DummyClassificationPlotRegistry,
)
from tests._support.classification.registries.score_collections import (
    DummyClassificationScoreCollectionRegistry,
)
from tests._support.classification.registries.scores import (
    DummyClassificationScoreRegistry,
)
from tests._support.classification.types.array_collections import (
    DummyClassificationArrayCollectionType,
)
from tests._support.classification.types.arrays import DummyClassificationArrayType
from tests._support.classification.types.plot_collections import (
    DummyClassificationPlotCollectionType,
)
from tests._support.classification.types.plots import DummyClassificationPlotType
from tests._support.classification.types.score_collections import (
    DummyClassificationScoreCollectionType,
)
from tests._support.classification.types.scores import DummyClassificationScoreType


class DummyClassificationEngine(
    DummyClassificationEngineBase[
        DummyClassificationScoreType,
        DummyClassificationArrayType,
        DummyClassificationPlotType,
        DummyClassificationScoreCollectionType,
        DummyClassificationArrayCollectionType,
        DummyClassificationPlotCollectionType,
    ]
):
    @classmethod
    def _get_score_registry(cls) -> type[DummyClassificationScoreRegistry]:
        return DummyClassificationScoreRegistry

    @classmethod
    def _get_array_registry(cls) -> type[DummyClassificationArrayRegistry]:
        return DummyClassificationArrayRegistry

    @classmethod
    def _get_plot_registry(cls) -> type[DummyClassificationPlotRegistry]:
        return DummyClassificationPlotRegistry

    @classmethod
    def _get_score_collection_registry(cls) -> type[DummyClassificationScoreCollectionRegistry]:
        return DummyClassificationScoreCollectionRegistry

    @classmethod
    def _get_array_collection_registry(cls) -> type[DummyClassificationArrayCollectionRegistry]:
        return DummyClassificationArrayCollectionRegistry

    @classmethod
    def _get_plot_collection_registry(cls) -> type[DummyClassificationPlotCollectionRegistry]:
        return DummyClassificationPlotCollectionRegistry
