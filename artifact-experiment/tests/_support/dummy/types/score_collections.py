from typing import TypeVar

from artifact_core.spi.artifact import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactCatalog, ArtifactType
from artifact_core.typing import ScoreCollection

from tests._support.dummy.resources import DummyArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyScoreCollectionType(
    ArtifactType[DummyArtifactResources, ScoreCollection, ArtifactHyperparamsT]
): ...


class DummyScoreCollections(ArtifactCatalog):
    FIRST_SCORE_COLLECTION = DummyScoreCollectionType(hyperparams_class=NoArtifactHyperparams)
    SECOND_SCORE_COLLECTION = DummyScoreCollectionType(hyperparams_class=NoArtifactHyperparams)
