from artifact_core._domains.regression.engine import GenericRegressionEngine

from tests._support.regression.registries.array_collections import (
    DummyRegressionArrayCollectionRegistry,
)
from tests._support.regression.registries.arrays import DummyRegressionArrayRegistry
from tests._support.regression.registries.plot_collections import (
    DummyRegressionPlotCollectionRegistry,
)
from tests._support.regression.registries.plots import DummyRegressionPlotRegistry
from tests._support.regression.registries.score_collections import (
    DummyRegressionScoreCollectionRegistry,
)
from tests._support.regression.registries.scores import DummyRegressionScoreRegistry
from tests._support.regression.resource_spec import DummyTargetSpec
from tests._support.regression.resources import DummyTargetStore


class DummyRegressionEngine(GenericRegressionEngine[DummyTargetStore, DummyTargetSpec]):
    @classmethod
    def _get_score_registry(cls) -> type[DummyRegressionScoreRegistry]:
        return DummyRegressionScoreRegistry

    @classmethod
    def _get_array_registry(cls) -> type[DummyRegressionArrayRegistry]:
        return DummyRegressionArrayRegistry

    @classmethod
    def _get_plot_registry(cls) -> type[DummyRegressionPlotRegistry]:
        return DummyRegressionPlotRegistry

    @classmethod
    def _get_score_collection_registry(cls) -> type[DummyRegressionScoreCollectionRegistry]:
        return DummyRegressionScoreCollectionRegistry

    @classmethod
    def _get_array_collection_registry(cls) -> type[DummyRegressionArrayCollectionRegistry]:
        return DummyRegressionArrayCollectionRegistry

    @classmethod
    def _get_plot_collection_registry(cls) -> type[DummyRegressionPlotCollectionRegistry]:
        return DummyRegressionPlotCollectionRegistry
