from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Score

from tests._support.regression.hyperparams.scores import DummyRegressionScoreHyperparams
from tests._support.regression.resources import DummyRegressionArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyRegressionScoreType(
    ArtifactType[DummyRegressionArtifactResources, Score, ArtifactHyperparamsT]
): ...


class DummyRegressionScores(ArtifactCatalog):
    DUMMY_SCORE = DummyRegressionScoreType(hyperparams_class=DummyRegressionScoreHyperparams)
