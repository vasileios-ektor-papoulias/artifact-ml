from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ScoreCollection
from artifact_core.table_comparison._hyperparams.score_collections.js import (
    JSDistanceScoresHyperparams,
)
from artifact_core.table_comparison._resources import TableComparisonArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class TableComparisonScoreCollectionType(
    ArtifactType[TableComparisonArtifactResources, ScoreCollection, ArtifactHyperparamsT]
): ...


class TableComparisonScoreCollections(ArtifactCatalog):
    JS_DISTANCE = TableComparisonScoreCollectionType(hyperparams_class=JSDistanceScoresHyperparams)
