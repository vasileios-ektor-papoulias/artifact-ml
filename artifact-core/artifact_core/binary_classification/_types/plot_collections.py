from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import PlotCollection
from artifact_core.binary_classification._hyperparams.plot_collections.confusion import (
    ConfusionMatrixPlotCollectionHyperparams,
)
from artifact_core.binary_classification._hyperparams.plot_collections.score_distribution import (
    ScoreDistributionPlotsHyperparams,
)
from artifact_core.binary_classification._hyperparams.plot_collections.threshold_variation import (
    ThresholdVariationCurvesHyperparams,
)
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResourcesBase

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class BinaryClassificationPlotCollectionType(
    ArtifactType[BinaryClassificationArtifactResourcesBase, PlotCollection, ArtifactHyperparamsT]
): ...


class BinaryClassificationPlotCollections(ArtifactCatalog):
    CONFUSION_MATRIX_PLOTS = BinaryClassificationPlotCollectionType(
        hyperparams_class=ConfusionMatrixPlotCollectionHyperparams
    )
    THRESHOLD_VARIATION_CURVES = BinaryClassificationPlotCollectionType(
        hyperparams_class=ThresholdVariationCurvesHyperparams
    )
    SCORE_PDF_PLOTS = BinaryClassificationPlotCollectionType(
        hyperparams_class=ScoreDistributionPlotsHyperparams
    )
