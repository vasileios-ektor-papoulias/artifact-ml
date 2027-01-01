from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ScoreCollection

from tests._support.base.resources import DummyArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyScoreCollectionType(
    ArtifactType[DummyArtifactResources, ScoreCollection, ArtifactHyperparamsT]
): ...


class DummyScoreCollections(ArtifactCatalog):
    DUMMY_SCORE_COLLECTION = DummyScoreCollectionType(hyperparams_class=NoArtifactHyperparams)
