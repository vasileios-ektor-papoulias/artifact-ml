from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ScoreCollection

from tests._support.classification.resources import DummyClassificationArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyClassificationScoreCollectionType(
    ArtifactType[DummyClassificationArtifactResources, ScoreCollection, ArtifactHyperparamsT]
): ...


class DummyClassificationScoreCollections(ArtifactCatalog):
    DUMMY_SCORE_COLLECTION = DummyClassificationScoreCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
