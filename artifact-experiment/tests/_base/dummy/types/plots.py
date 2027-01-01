from artifact_core.spi.artifact import NoArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactKey, ArtifactType


class DummyPlotType(ArtifactType):
    FIRST_PLOT = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    SECOND_PLOT = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
