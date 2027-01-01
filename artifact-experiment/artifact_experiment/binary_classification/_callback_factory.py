from artifact_core.binary_classification import (
    BinaryClassificationArrayCollectionType,
    BinaryClassificationArrayType,
    BinaryClassificationPlotCollectionType,
    BinaryClassificationPlotType,
    BinaryClassificationScoreCollectionType,
    BinaryClassificationScoreType,
)
from artifact_core.binary_classification.spi import (
    BinaryClassificationArrayCollectionRegistry,
    BinaryClassificationArrayRegistry,
    BinaryClassificationArtifactResources,
    BinaryClassificationPlotCollectionRegistry,
    BinaryClassificationPlotRegistry,
    BinaryClassificationScoreCollectionRegistry,
    BinaryClassificationScoreRegistry,
    BinaryClassSpecProtocol,
)

from artifact_experiment._base.components.factories.artifact import ArtifactCallbackFactory


class BinaryClassificationCallbackFactory(
    ArtifactCallbackFactory[
        BinaryClassificationArtifactResources,
        BinaryClassSpecProtocol,
        BinaryClassificationScoreType,
        BinaryClassificationArrayType,
        BinaryClassificationPlotType,
        BinaryClassificationScoreCollectionType,
        BinaryClassificationArrayCollectionType,
        BinaryClassificationPlotCollectionType,
    ]
):
    # The registries name the base class of the resources, and a registry is invariant in them.
    @staticmethod
    def _get_score_registry() -> type[BinaryClassificationScoreRegistry]:  # type: ignore[override]
        return BinaryClassificationScoreRegistry

    @staticmethod
    def _get_array_registry() -> type[BinaryClassificationArrayRegistry]:  # type: ignore[override]
        return BinaryClassificationArrayRegistry

    @staticmethod
    def _get_plot_registry() -> type[BinaryClassificationPlotRegistry]:  # type: ignore[override]
        return BinaryClassificationPlotRegistry

    @staticmethod
    def _get_score_collection_registry() -> type[BinaryClassificationScoreCollectionRegistry]:  # type: ignore[override]
        return BinaryClassificationScoreCollectionRegistry

    @staticmethod
    def _get_array_collection_registry() -> type[BinaryClassificationArrayCollectionRegistry]:  # type: ignore[override]
        return BinaryClassificationArrayCollectionRegistry

    @staticmethod
    def _get_plot_collection_registry() -> type[BinaryClassificationPlotCollectionRegistry]:  # type: ignore[override]
        return BinaryClassificationPlotCollectionRegistry
