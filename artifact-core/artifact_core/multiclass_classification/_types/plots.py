from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Plot
from artifact_core.multiclass_classification._hyperparams.arrays.confusion import (
    ConfusionMatrixHyperparams,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResourcesBase,
)

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class MulticlassClassificationPlotType(
    ArtifactType[MulticlassClassificationArtifactResourcesBase, Plot, ArtifactHyperparamsT]
): ...


class MulticlassClassificationPlots(ArtifactCatalog):
    CONFUSION_MATRIX_PLOT = MulticlassClassificationPlotType(
        hyperparams_class=ConfusionMatrixHyperparams
    )
    GROUND_TRUTH_PROB_PDF = MulticlassClassificationPlotType(
        hyperparams_class=NoArtifactHyperparams
    )
