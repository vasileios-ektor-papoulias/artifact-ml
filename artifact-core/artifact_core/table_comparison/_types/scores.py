from artifact_core._base.primitives.artifact_key import ArtifactKey
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core.table_comparison._hyperparams.scores import (
    CorrelationDistanceScoreHyperparams,
    MeanJSDistanceScoreHyperparams,
)


class TableComparisonScoreType(ArtifactType):
    MEAN_JS_DISTANCE = ArtifactKey(hyperparams_class=MeanJSDistanceScoreHyperparams)
    CORRELATION_DISTANCE = ArtifactKey(hyperparams_class=CorrelationDistanceScoreHyperparams)
