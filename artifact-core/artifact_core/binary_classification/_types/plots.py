from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Plot
from artifact_core.binary_classification._hyperparams.plots.confusion import (
    ConfusionMatrixPlotHyperparams,
)
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResourcesBase

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class BinaryClassificationPlotType(
    ArtifactType[BinaryClassificationArtifactResourcesBase, Plot, ArtifactHyperparamsT]
): ...


class BinaryClassificationPlots(ArtifactCatalog):
    CONFUSION_MATRIX_PLOT = BinaryClassificationPlotType(
        hyperparams_class=ConfusionMatrixPlotHyperparams
    )
    ROC_CURVE = BinaryClassificationPlotType(hyperparams_class=NoArtifactHyperparams)
    PR_CURVE = BinaryClassificationPlotType(hyperparams_class=NoArtifactHyperparams)
    DET_CURVE = BinaryClassificationPlotType(hyperparams_class=NoArtifactHyperparams)
    RECALL_THRESHOLD_CURVE = BinaryClassificationPlotType(hyperparams_class=NoArtifactHyperparams)
    PRECISION_THRESHOLD_CURVE = BinaryClassificationPlotType(
        hyperparams_class=NoArtifactHyperparams
    )
    SCORE_PDF = BinaryClassificationPlotType(hyperparams_class=NoArtifactHyperparams)
    GROUND_TRUTH_PROB_PDF = BinaryClassificationPlotType(hyperparams_class=NoArtifactHyperparams)
