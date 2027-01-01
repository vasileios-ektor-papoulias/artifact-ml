from artifact_core.spi.artifact import NoArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactKey, ArtifactType


class DummyPlotCollectionType(ArtifactType):
    FIRST_PLOT_COLLECTION = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    SECOND_PLOT_COLLECTION = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
