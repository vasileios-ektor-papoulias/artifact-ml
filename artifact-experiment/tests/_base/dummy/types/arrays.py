from artifact_core.spi.artifact import NoArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactKey, ArtifactType


class DummyArrayType(ArtifactType):
    FIRST_ARRAY = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    SECOND_ARRAY = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
