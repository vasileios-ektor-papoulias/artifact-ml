from typing import TypeVar

from artifact_core.spi.artifact import ArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactCatalog, ArtifactType
from artifact_core.typing import Score

from tests._support.dummy.hyperparams.scores import (
    CustomScoreHyperparams,
    OffsetScoreHyperparams,
    PowerScoreHyperparams,
)
from tests._support.dummy.resources import DummyArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyScoreType(ArtifactType[DummyArtifactResources, Score, ArtifactHyperparamsT]): ...


class DummyScores(ArtifactCatalog):
    OFFSET_SCORE = DummyScoreType(hyperparams_class=OffsetScoreHyperparams)
    POWER_SCORE = DummyScoreType(hyperparams_class=PowerScoreHyperparams)


class CustomScores(DummyScores):
    CUSTOM_SCORE = DummyScoreType(hyperparams_class=CustomScoreHyperparams)
