from artifact_core._domains.classification.engine import ClassificationEngine

from tests._support.classification.registries.array_collections import (
    DummyClassificationArrayCollectionRegistry,
)
from tests._support.classification.registries.arrays import DummyClassificationArrayRegistry
from tests._support.classification.registries.plot_collections import (
    DummyClassificationPlotCollectionRegistry,
)
from tests._support.classification.registries.plots import DummyClassificationPlotRegistry
from tests._support.classification.registries.score_collections import (
    DummyClassificationScoreCollectionRegistry,
)
from tests._support.classification.registries.scores import DummyClassificationScoreRegistry
from tests._support.classification.resource_spec import DummyClassSpec
from tests._support.classification.resources import DummyClassificationResults, DummyClassStore


class DummyClassificationEngine(
    ClassificationEngine[DummyClassStore, DummyClassificationResults, DummyClassSpec]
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
