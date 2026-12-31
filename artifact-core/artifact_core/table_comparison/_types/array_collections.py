from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.primitives.artifact_key import ArtifactKey
from artifact_core._base.primitives.artifact_type import ArtifactType


class TableComparisonArrayCollectionType(ArtifactType):
    MEAN_JUXTAPOSITION = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    STD_JUXTAPOSITION = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    VARIANCE_JUXTAPOSITION = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    MEDIAN_JUXTAPOSITION = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    FIRST_QUARTILE_JUXTAPOSITION = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    THIRD_QUARTILE_JUXTAPOSITION = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    MIN_JUXTAPOSITION = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    MAX_JUXTAPOSITION = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
