from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Array
from artifact_core.binary_classification._hyperparams.arrays.confusion import (
    ConfusionMatrixHyperparams,
)
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResourcesBase

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class BinaryClassificationArrayType(
    ArtifactType[BinaryClassificationArtifactResourcesBase, Array, ArtifactHyperparamsT]
): ...


class BinaryClassificationArrays(ArtifactCatalog):
    CONFUSION_MATRIX = BinaryClassificationArrayType(hyperparams_class=ConfusionMatrixHyperparams)
    """Rows: true class, positive first. Columns: predicted class, positive first."""
    ROC_CURVE = BinaryClassificationArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each decision threshold, from the highest to the lowest.

    Columns: false positive rate, true positive rate, threshold. The first threshold is infinite:
    no item is predicted positive. No rows if a class has no items.
    """
    PR_CURVE = BinaryClassificationArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each decision threshold, from the lowest to the highest.

    Columns: recall, precision, threshold. The last threshold is infinite: no item is predicted
    positive.
    """
    DET_CURVE = BinaryClassificationArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each decision threshold, from the lowest to the highest.

    Columns: false positive rate, false negative rate, threshold. Thresholds so low that no item is
    a false negative have one row, the highest of them. Thresholds so high that no item is a false
    positive have one row, the lowest of them. No rows if a class has no items.
    """
    RECALL_THRESHOLD_CURVE = BinaryClassificationArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each decision threshold, from the highest to the lowest.

    Columns: threshold, recall. No rows if a class has no items.
    """
    PRECISION_THRESHOLD_CURVE = BinaryClassificationArrayType(
        hyperparams_class=NoArtifactHyperparams
    )
    """One row for each decision threshold, from the lowest to the highest.

    Columns: threshold, precision.
    """
    SCORE_PDF = BinaryClassificationArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each bin of the predicted probabilities of the positive class.

    Columns: series, left edge, right edge, density, smoothed density at the centre of the bin.
    Series 0 holds the items whose true class is the positive one, series 1 the others. The smoothed
    density is NaN for a series whose values are all equal.
    """
    GROUND_TRUTH_PROB_PDF = BinaryClassificationArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each bin of the predicted probabilities of the true classes.

    Columns: series, left edge, right edge, density, smoothed density at the centre of the bin.
    There is one series, number 0. The smoothed density is NaN if all values are equal.
    """
