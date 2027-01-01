from artifact_core.spi.artifact import NoArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactKey, ArtifactType


class DummyScoreCollectionType(ArtifactType):
    FIRST_SCORE_COLLECTION = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    SECOND_SCORE_COLLECTION = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
