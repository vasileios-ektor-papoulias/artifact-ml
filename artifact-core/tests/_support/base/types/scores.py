from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Score

from tests._support.base.hyperparams.scores import DummyScoreHyperparams
from tests._support.base.resources import DummyArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyScoreType(ArtifactType[DummyArtifactResources, Score, ArtifactHyperparamsT]): ...


class DummyScores(ArtifactCatalog):
    DUMMY_SCORE_ARTIFACT = DummyScoreType(hyperparams_class=DummyScoreHyperparams)
    NO_HYPERPARAMS_ARTIFACT = DummyScoreType(hyperparams_class=NoArtifactHyperparams)
    IN_ALTERNATIVE_REGISTRY = DummyScoreType(hyperparams_class=NoArtifactHyperparams)
    NOT_REGISTERED = DummyScoreType(hyperparams_class=NoArtifactHyperparams)
