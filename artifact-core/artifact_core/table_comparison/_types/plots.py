from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.primitives.artifact_key import ArtifactKey
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core.table_comparison._hyperparams.plots import (
    CorrelationHeatmapJuxtapositionPlotHyperparams,
    PCAJuxtapositionPlotHyperparams,
    TruncatedSVDJuxtapositionPlotHyperparams,
    TSNEJuxtapositionPlotHyperparams,
)


class TableComparisonPlotType(ArtifactType):
    PDF = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    CDF = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    DESCRIPTIVE_STATS_ALIGNMENT = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    MEAN_ALIGNMENT = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    STD_ALIGNMENT = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    VARIANCE_ALIGNMENT = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    MEDIAN_ALIGNMENT = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    FIRST_QUARTILE_ALIGNMENT = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    THIRD_QUARTILE_ALIGNMENT = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    MIN_ALIGNMENT = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    MAX_ALIGNMENT = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    CORRELATION_HEATMAP_JUXTAPOSITION = ArtifactKey(
        hyperparams_class=CorrelationHeatmapJuxtapositionPlotHyperparams
    )
    PCA_JUXTAPOSITION = ArtifactKey(hyperparams_class=PCAJuxtapositionPlotHyperparams)
    TRUNCATED_SVD_JUXTAPOSITION = ArtifactKey(
        hyperparams_class=TruncatedSVDJuxtapositionPlotHyperparams
    )
    TSNE_JUXTAPOSITION = ArtifactKey(hyperparams_class=TSNEJuxtapositionPlotHyperparams)
