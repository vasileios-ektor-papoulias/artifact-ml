from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ScoreCollection

from tests._support.regression.resources import DummyRegressionArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyRegressionScoreCollectionType(
    ArtifactType[DummyRegressionArtifactResources, ScoreCollection, ArtifactHyperparamsT]
): ...


class DummyRegressionScoreCollections(ArtifactCatalog):
    DUMMY_SCORE_COLLECTION = DummyRegressionScoreCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
