from artifact_core.spi.orchestration import ArtifactKey, ArtifactType

from tests._support.dummy.hyperparams.scores import OffsetScoreHyperparams, PowerScoreHyperparams


class DummyScoreType(ArtifactType):
    OFFSET_SCORE = ArtifactKey(hyperparams_class=OffsetScoreHyperparams)
    POWER_SCORE = ArtifactKey(hyperparams_class=PowerScoreHyperparams)
