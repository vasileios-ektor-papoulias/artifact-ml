from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Score

from tests._support.classification.hyperparams.scores import DummyClassificationScoreHyperparams
from tests._support.classification.resources import DummyClassificationArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyClassificationScoreType(
    ArtifactType[DummyClassificationArtifactResources, Score, ArtifactHyperparamsT]
): ...


class DummyClassificationScores(ArtifactCatalog):
    DUMMY_SCORE = DummyClassificationScoreType(
        hyperparams_class=DummyClassificationScoreHyperparams
    )
