from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Score

from tests._support.dataset_comparison.hyperparams.scores import (
    DummyDatasetComparisonScoreHyperparams,
)
from tests._support.dataset_comparison.resources import DummyDatasetComparisonArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyDatasetComparisonScoreType(
    ArtifactType[DummyDatasetComparisonArtifactResources, Score, ArtifactHyperparamsT]
): ...


class DummyDatasetComparisonScores(ArtifactCatalog):
    DUMMY_SCORE = DummyDatasetComparisonScoreType(
        hyperparams_class=DummyDatasetComparisonScoreHyperparams
    )
