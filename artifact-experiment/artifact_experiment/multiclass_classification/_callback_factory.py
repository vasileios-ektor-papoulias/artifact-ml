from artifact_core.multiclass_classification.spi import (
    ClassSpecProtocol,
    MulticlassClassificationArrayCollectionRegistry,
    MulticlassClassificationArrayRegistry,
    MulticlassClassificationArtifactResourcesBase,
    MulticlassClassificationPlotCollectionRegistry,
    MulticlassClassificationPlotRegistry,
    MulticlassClassificationScoreCollectionRegistry,
    MulticlassClassificationScoreRegistry,
)

from artifact_experiment._base.components.factories.artifact import ArtifactCallbackFactory


class MulticlassClassificationCallbackFactory(
    ArtifactCallbackFactory[MulticlassClassificationArtifactResourcesBase, ClassSpecProtocol]
):
    @staticmethod
    def _get_score_registry() -> type[MulticlassClassificationScoreRegistry]:
        return MulticlassClassificationScoreRegistry

    @staticmethod
    def _get_array_registry() -> type[MulticlassClassificationArrayRegistry]:
        return MulticlassClassificationArrayRegistry

    @staticmethod
    def _get_plot_registry() -> type[MulticlassClassificationPlotRegistry]:
        return MulticlassClassificationPlotRegistry

    @staticmethod
    def _get_score_collection_registry() -> type[MulticlassClassificationScoreCollectionRegistry]:
        return MulticlassClassificationScoreCollectionRegistry

    @staticmethod
    def _get_array_collection_registry() -> type[MulticlassClassificationArrayCollectionRegistry]:
        return MulticlassClassificationArrayCollectionRegistry

    @staticmethod
    def _get_plot_collection_registry() -> type[MulticlassClassificationPlotCollectionRegistry]:
        return MulticlassClassificationPlotCollectionRegistry
