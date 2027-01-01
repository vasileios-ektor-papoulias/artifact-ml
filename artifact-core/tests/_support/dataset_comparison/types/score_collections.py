from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ScoreCollection

from tests._support.dataset_comparison.resources import DummyDatasetComparisonArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyDatasetComparisonScoreCollectionType(
    ArtifactType[DummyDatasetComparisonArtifactResources, ScoreCollection, ArtifactHyperparamsT]
): ...


class DummyDatasetComparisonScoreCollections(ArtifactCatalog):
    DUMMY_SCORE_COLLECTION = DummyDatasetComparisonScoreCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
