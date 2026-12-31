from artifact_core._base.primitives.artifact_key import ArtifactKey
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core.table_comparison._hyperparams.score_collections import (
    JSDistanceScoresHyperparams,
)


class TableComparisonScoreCollectionType(ArtifactType):
    JS_DISTANCE = ArtifactKey(hyperparams_class=JSDistanceScoresHyperparams)
