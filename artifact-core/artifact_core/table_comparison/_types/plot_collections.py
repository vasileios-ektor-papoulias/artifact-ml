from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.primitives.artifact_key import ArtifactKey
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core.table_comparison._hyperparams.plot_collections import (
    CorrelationHeatmapsHyperparams,
)


class TableComparisonPlotCollectionType(ArtifactType):
    PDF = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    CDF = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    CORRELATION_HEATMAPS = ArtifactKey(hyperparams_class=CorrelationHeatmapsHyperparams)
