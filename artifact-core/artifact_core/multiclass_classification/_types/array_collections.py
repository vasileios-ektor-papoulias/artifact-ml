from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ArrayCollection
from artifact_core.multiclass_classification._hyperparams.array_collections.confusion import (
    ConfusionMatrixCollectionHyperparams,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResourcesBase,
)

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class MulticlassClassificationArrayCollectionType(
    ArtifactType[
        MulticlassClassificationArtifactResourcesBase, ArrayCollection, ArtifactHyperparamsT
    ]
): ...


class MulticlassClassificationArrayCollections(ArtifactCatalog):
    CONFUSION_MATRICES = MulticlassClassificationArrayCollectionType(
        hyperparams_class=ConfusionMatrixCollectionHyperparams
    )
    """One array for each normalization, under its name, e.g. `TRUE`.

    Rows: true class. Columns: predicted class. Both in the order of the class specification.
    """
    ROC_CURVES = MulticlassClassificationArrayCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
    """One array for each class against the rest, under the name of the class.

    One row for each decision threshold, from the highest to the lowest. Columns: false positive
    rate, true positive rate, threshold. The first threshold is infinite: no item is predicted to be
    of the class. No rows if the class has no items or all of them.
    """
    PR_CURVES = MulticlassClassificationArrayCollectionType(hyperparams_class=NoArtifactHyperparams)
    """One array for each class against the rest, under the name of the class.

    One row for each decision threshold, from the lowest to the highest. Columns: recall, precision,
    threshold. The last threshold is infinite: no item is predicted to be of the class. No rows if
    the class has no items.
    """
