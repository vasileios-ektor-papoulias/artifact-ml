from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ArrayCollection
from artifact_core.binary_classification._hyperparams.array_collections.confusion import (
    ConfusionMatrixCollectionHyperparams,
)
from artifact_core.binary_classification._hyperparams.plot_collections.score_distribution import (
    ScoreDistributionPlotsHyperparams,
)
from artifact_core.binary_classification._hyperparams.plot_collections.threshold_variation import (
    ThresholdVariationCurvesHyperparams,
)
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResourcesBase

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class BinaryClassificationArrayCollectionType(
    ArtifactType[BinaryClassificationArtifactResourcesBase, ArrayCollection, ArtifactHyperparamsT]
): ...


class BinaryClassificationArrayCollections(ArtifactCatalog):
    CONFUSION_MATRICES = BinaryClassificationArrayCollectionType(
        hyperparams_class=ConfusionMatrixCollectionHyperparams
    )
    """One array for each normalization, under its name, e.g. `TRUE`.

    Rows: true class, positive first. Columns: predicted class, positive first.
    """
    THRESHOLD_VARIATION_CURVES = BinaryClassificationArrayCollectionType(
        hyperparams_class=ThresholdVariationCurvesHyperparams
    )
    """One array for each curve, under the value of its type, e.g. `roc`.

    Each has the rows and columns of the array of that curve alone, e.g.
    `BinaryClassificationArrays.ROC_CURVE`.
    """
    SCORE_PDFS = BinaryClassificationArrayCollectionType(
        hyperparams_class=ScoreDistributionPlotsHyperparams
    )
    """One array for each split of the items by true class, under its name, e.g. `ALL`.

    One row for each bin of the predicted probabilities of the positive class. Columns: series,
    left edge, right edge, density, smoothed density at the centre of the bin. There is one series,
    number 0. The smoothed density is NaN if all values are equal.
    """
