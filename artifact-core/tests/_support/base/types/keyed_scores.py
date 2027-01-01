from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.primitives.artifact_key import ArtifactKey
from artifact_core._base.primitives.artifact_type import ArtifactType

from tests._support.base.hyperparams.keyed_scores import (
    OffsetScoreHyperparams,
    PowerScoreHyperparams,
)


class DummyKeyedScoreType(ArtifactType):
    OFFSET_SCORE = ArtifactKey(hyperparams_class=OffsetScoreHyperparams)
    POWER_SCORE = ArtifactKey(hyperparams_class=PowerScoreHyperparams)
    IDENTITY_SCORE = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    NEGATED_SCORE = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    STRING_VALUED_SCORE = "string_valued_score"
