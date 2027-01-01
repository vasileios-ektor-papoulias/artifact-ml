from tests._domains.classification.dummy.engine.base import DummyClassificationEngineBase
from tests._domains.classification.dummy.registries.array_collections import (
    DummyClassificationArrayCollectionRegistry,
)
from tests._domains.classification.dummy.registries.arrays import (
    DummyClassificationArrayRegistry,
)
from tests._domains.classification.dummy.registries.plot_collections import (
    DummyClassificationPlotCollectionRegistry,
)
from tests._domains.classification.dummy.registries.plots import (
    DummyClassificationPlotRegistry,
)
from tests._domains.classification.dummy.registries.score_collections import (
    DummyClassificationScoreCollectionRegistry,
)
from tests._domains.classification.dummy.registries.scores import (
    DummyClassificationScoreRegistry,
)
from tests._domains.classification.dummy.types.array_collections import (
    DummyClassificationArrayCollectionType,
)
from tests._domains.classification.dummy.types.arrays import DummyClassificationArrayType
from tests._domains.classification.dummy.types.plot_collections import (
    DummyClassificationPlotCollectionType,
)
from tests._domains.classification.dummy.types.plots import DummyClassificationPlotType
from tests._domains.classification.dummy.types.score_collections import (
    DummyClassificationScoreCollectionType,
)
from tests._domains.classification.dummy.types.scores import DummyClassificationScoreType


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
