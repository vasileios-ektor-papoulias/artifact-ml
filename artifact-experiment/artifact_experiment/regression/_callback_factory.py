from artifact_core.regression.spi import (
    RegressionArrayCollectionRegistry,
    RegressionArrayRegistry,
    RegressionArtifactResources,
    RegressionPlotCollectionRegistry,
    RegressionPlotRegistry,
    RegressionScoreCollectionRegistry,
    RegressionScoreRegistry,
    TargetSpecProtocol,
)

from artifact_experiment._base.components.factories.artifact import ArtifactCallbackFactory


class RegressionCallbackFactory(
    ArtifactCallbackFactory[RegressionArtifactResources, TargetSpecProtocol]
):
    @staticmethod
    def _get_score_registry() -> type[RegressionScoreRegistry]:
        return RegressionScoreRegistry

    @staticmethod
    def _get_array_registry() -> type[RegressionArrayRegistry]:
        return RegressionArrayRegistry

    @staticmethod
    def _get_plot_registry() -> type[RegressionPlotRegistry]:
        return RegressionPlotRegistry

    @staticmethod
    def _get_score_collection_registry() -> type[RegressionScoreCollectionRegistry]:
        return RegressionScoreCollectionRegistry

    @staticmethod
    def _get_array_collection_registry() -> type[RegressionArrayCollectionRegistry]:
        return RegressionArrayCollectionRegistry

    @staticmethod
    def _get_plot_collection_registry() -> type[RegressionPlotCollectionRegistry]:
        return RegressionPlotCollectionRegistry
