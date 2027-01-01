from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ArrayCollection
from artifact_core.table_comparison._resources import TableComparisonArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class TableComparisonArrayCollectionType(
    ArtifactType[TableComparisonArtifactResources, ArrayCollection, ArtifactHyperparamsT]
): ...


class TableComparisonArrayCollections(ArtifactCatalog):
    MEAN_JUXTAPOSITION = TableComparisonArrayCollectionType(hyperparams_class=NoArtifactHyperparams)
    STD_JUXTAPOSITION = TableComparisonArrayCollectionType(hyperparams_class=NoArtifactHyperparams)
    VARIANCE_JUXTAPOSITION = TableComparisonArrayCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
    MEDIAN_JUXTAPOSITION = TableComparisonArrayCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
    FIRST_QUARTILE_JUXTAPOSITION = TableComparisonArrayCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
    THIRD_QUARTILE_JUXTAPOSITION = TableComparisonArrayCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
    MIN_JUXTAPOSITION = TableComparisonArrayCollectionType(hyperparams_class=NoArtifactHyperparams)
    MAX_JUXTAPOSITION = TableComparisonArrayCollectionType(hyperparams_class=NoArtifactHyperparams)
