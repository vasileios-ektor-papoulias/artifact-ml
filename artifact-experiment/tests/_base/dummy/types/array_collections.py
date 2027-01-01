from artifact_core.spi.artifact import NoArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactKey, ArtifactType


class DummyArrayCollectionType(ArtifactType):
    FIRST_ARRAY_COLLECTION = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    SECOND_ARRAY_COLLECTION = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
