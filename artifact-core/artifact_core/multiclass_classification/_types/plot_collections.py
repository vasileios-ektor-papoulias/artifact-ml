from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import PlotCollection
from artifact_core.multiclass_classification._hyperparams.array_collections.confusion import (
    ConfusionMatrixCollectionHyperparams,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResourcesBase,
)

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class MulticlassClassificationPlotCollectionType(
    ArtifactType[
        MulticlassClassificationArtifactResourcesBase, PlotCollection, ArtifactHyperparamsT
    ]
): ...


class MulticlassClassificationPlotCollections(ArtifactCatalog):
    CONFUSION_MATRIX_PLOTS = MulticlassClassificationPlotCollectionType(
        hyperparams_class=ConfusionMatrixCollectionHyperparams
    )
    ROC_CURVES = MulticlassClassificationPlotCollectionType(hyperparams_class=NoArtifactHyperparams)
    PR_CURVES = MulticlassClassificationPlotCollectionType(hyperparams_class=NoArtifactHyperparams)
