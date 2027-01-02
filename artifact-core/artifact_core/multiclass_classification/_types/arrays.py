from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Array
from artifact_core.multiclass_classification._hyperparams.arrays.confusion import (
    ConfusionMatrixHyperparams,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResourcesBase,
)

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class MulticlassClassificationArrayType(
    ArtifactType[MulticlassClassificationArtifactResourcesBase, Array, ArtifactHyperparamsT]
): ...


class MulticlassClassificationArrays(ArtifactCatalog):
    CONFUSION_MATRIX = MulticlassClassificationArrayType(
        hyperparams_class=ConfusionMatrixHyperparams
    )
    """Rows: true class. Columns: predicted class. Both in the order of the class specification."""
    GROUND_TRUTH_PROB_PDF = MulticlassClassificationArrayType(
        hyperparams_class=NoArtifactHyperparams
    )
    """One row for each bin of the predicted probabilities of the true classes.

    Columns: series, left edge, right edge, density, smoothed density at the centre of the bin.
    There is one series, number 0. The smoothed density is NaN if all values are equal.
    """
