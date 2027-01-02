from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Score
from artifact_core.table_comparison._hyperparams.scores.correlation import (
    CorrelationDistanceScoreHyperparams,
)
from artifact_core.table_comparison._hyperparams.scores.mean_js import (
    MeanJSDistanceScoreHyperparams,
)
from artifact_core.table_comparison._resources import TableComparisonArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class TableComparisonScoreType(
    ArtifactType[TableComparisonArtifactResources, Score, ArtifactHyperparamsT]
): ...


class TableComparisonScores(ArtifactCatalog):
    MEAN_JS_DISTANCE = TableComparisonScoreType(hyperparams_class=MeanJSDistanceScoreHyperparams)
    CORRELATION_DISTANCE = TableComparisonScoreType(
        hyperparams_class=CorrelationDistanceScoreHyperparams
    )
